// SPDX-License-Identifier: GPL-3.0-only
#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/native/native_far_ground.h"
#include "runtime/native/native_stage_ground.h"
#include "runtime/native/native_stage_objects.h"   // issue 136 M2
// ps2_runtime.h before the renderer headers: on Windows they bring in <windows.h>, whose EXCEPTION_BREAKPOINT macro
// would break ps2_runtime.h's enum of the same name.
#include "ps2_runtime.h"
#include "gs_vulkan_scanout.h"
#include "gs_texture_replace.h"
#include "gs_native_renderer.h"
#include "vulkan_pipeline_cache.h"
#include "vulkan_pipeline_hooks.h"
#include "runtime/gs/vulkan_pipeline_stats.h"
#include "gs_vulkan_share.h"
#include "runtime/native/native_scene.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "runtime/state_archive.h"
#include "gs_interface.hpp"
#include "context.hpp"
#include "thread_id.hpp"
#include <algorithm>
#include <chrono>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include "runtime/wait_times.h"   // DW5XL-DEBUG issue 109

namespace
{
constexpr uint32_t vramBytes = 4u << 20;
using Reg = ParallelGS::RegisterAddr;
uint64_t tex0Bits(const GSTex0Reg &t, bool load)
{
    return t.tbp0 | (uint64_t(t.tbw) << 14) | (uint64_t(t.psm) << 20) |
        (uint64_t(t.tw) << 26) | (uint64_t(t.th) << 30) | (uint64_t(t.tcc) << 34) |
        (uint64_t(t.tfx) << 35) | (uint64_t(t.cbp) << 37) | (uint64_t(t.cpsm) << 51) |
        (uint64_t(t.csm) << 55) | (uint64_t(t.csa) << 56) | (uint64_t(load ? t.cld : 0) << 61);
}
uint64_t texclutBits(const GSTexClutReg &t)
{
    return t.cbw | (uint64_t(t.cou) << 6) | (uint64_t(t.cov) << 12);
}
uint32_t transferBits(uint8_t psm)
{
    return uint32_t(GSMem::BitsPerPixel(GSMem::PixelStorageMode(psm)));
}
}

struct GSVulkanBackend::Impl
{
    // Declaration order ensures interface dies before device before context.
    // Issue 103 step 2: the context is shared with the SDL window (gs_vulkan_share.h), so it is a handle: it lives as
    // long as the renderer or the window still uses it.
    bool surfaces = false;   // set by makeContext: the window can present on this device
    Vulkan::ContextHandle contextHandle = makeContext(surfaces);
    Vulkan::Context &context = *contextHandle;
    std::shared_ptr<std::mutex> queueLock = std::make_shared<std::mutex>();
    Vulkan::Device device;

    // Issue 103 step 2: the instance gets every surface extension the loader has and the device the swapchain, so
    // the SDL window can present on this device (one VkDevice); without them (or PS2X_SHARED_DEVICE=0) as before.
    // DW5XL-DEBUG: on a CPU Vulkan driver (tools and tests, PS2X_ALLOW_SOFTWARE_VULKAN=1) descriptor buffers and
    // heaps stay off: Mesa's lavapipe 25.2 crashes graphics pipelines that use them (issue 101 work log).
    static Vulkan::ContextHandle makeContext(bool &surfaces)
    {
        if (!Vulkan::Context::init_loader(nullptr))
            throw std::runtime_error("Vulkan loader is unavailable");
        const char *software = std::getenv("PS2X_ALLOW_SOFTWARE_VULKAN");
        const bool plainDescriptors = software && software[0] == '1';
        const Vulkan::ContextCreationFlags flags =
            Vulkan::CONTEXT_CREATION_ENABLE_PUSH_DESCRIPTOR_BIT |
            (plainDescriptors ? 0 : Vulkan::CONTEXT_CREATION_ENABLE_DESCRIPTOR_HEAP_BIT |
                                    Vulkan::CONTEXT_CREATION_ENABLE_DESCRIPTOR_BUFFER_BIT);
        std::vector<const char *> instanceExt;
        const char *sharedEnv = std::getenv("PS2X_SHARED_DEVICE");
        if (!(sharedEnv && sharedEnv[0] == '0'))
        {
            uint32_t count = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> props(count);
            vkEnumerateInstanceExtensionProperties(nullptr, &count, props.data());
            static const char *const kSurface[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_KHR_win32_surface", "VK_KHR_xlib_surface",
                                                   "VK_KHR_xcb_surface", "VK_KHR_wayland_surface", "VK_EXT_headless_surface",
                                                   "VK_EXT_metal_surface"};
            bool hasSurface = false;
            for (const char *name : kSurface)
                for (const auto &p : props)
                    if (std::strcmp(p.extensionName, name) == 0)
                    {
                        instanceExt.push_back(name);
                        hasSurface = hasSurface || std::strcmp(name, VK_KHR_SURFACE_EXTENSION_NAME) == 0;
                    }
            if (!hasSurface) instanceExt.clear();
        }
        static const char *const kSwapchain[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
        auto handle = Util::make_handle<Vulkan::Context>();
        handle->set_num_thread_indices(1);
        surfaces = !instanceExt.empty() &&
                   handle->init_instance_and_device(instanceExt.data(), uint32_t(instanceExt.size()), kSwapchain, 1,
                                                    flags | Vulkan::CONTEXT_CREATION_ENABLE_ADVANCED_WSI_BIT);
        if (!surfaces)
        {
            if (!instanceExt.empty())
                std::fprintf(stderr, "[gs:vulkan] no device with a swapchain: the window gets its own Vulkan device\n");
            handle = Util::make_handle<Vulkan::Context>();
            handle->set_num_thread_indices(1);
            if (!handle->init_instance_and_device(nullptr, 0, nullptr, 0, flags))
                throw std::runtime_error("Vulkan device creation failed");
        }
        ps2x::vkpipe::install(*handle);   // DW5XL-DEBUG issue 103 (A4): pipelines built during play are counted
        return handle;
    }
    ParallelGS::GSInterface gs;
    mutable std::mutex mutex;
    std::vector<uint8_t> snapshot = std::vector<uint8_t>(vramBytes);
    GSCpuBackend scanout;
    ReusableFieldWeaver fieldWeaver;
    VulkanGsScanoutState scanoutState;
    std::array<uint64_t, 128> state{};
    std::array<bool, 128> valid{};
    // DW5XL: texture dumps and replacements (null unless a textures folder or PS2X_TEXTURE_DUMP asks for them).
    // Made at the game's first upload or draw: the backend exists before the program (and its serial) is loaded.
    std::unique_ptr<ps2x::gs::GSTextureReplacer> textures;
    bool texturesChecked = false;
    void ensureTextures()
    {
        if (texturesChecked || PS2Runtime::getIoPaths().elfPath.empty()) return;
        texturesChecked = true;
        textures = ps2x::gs::GSTextureReplacer::createFromEnvironment();
        // Issue 101: native drawing decodes textures from the replacer's memory copy, wanted or not.
        // (always: the renderer can be switched on later in PC SETTINGS; paraLLEl-GS asks it only when wanted)
        const bool wanted = textures != nullptr;
        if (!textures) textures = ps2x::gs::GSTextureReplacer::createForTest();
        static_assert(ParallelGS::GSInterface::kReplacementImageMisc == ps2x::gs::kReplacementImageMisc,
                      "patch 0007 and the texture replacer must mark replacement images the same way");
        if (wanted)
        {
            // The game's own TEX0: the descriptor's copy has the palette address (CBP) and CSA cleared, and the
            // PCSX2 name hashes the palette found there.
            gs.set_texture_replacement([this](const ParallelGS::TextureDescriptor &desc, uint64_t tex0, uint64_t texa,
                                              uint64_t clamp, bool &pending) {
                return textures->lookup(device, tex0, texa, clamp, desc.rect.x, desc.rect.y, desc.rect.width,
                                        desc.rect.height, pending);
            });
        }
    }
    GSTransferCommand transfer{};
    GSTransferSnapshot transferState{};
    uint64_t uploadedBytes = 0;
    std::vector<uint8_t> uploadTail;
    std::vector<uint8_t> fifo;
    size_t fifoRead = 0;
    bool initialized = false;
    bool dirty = false;
    uint64_t draws = 0;
    uint64_t gpuPresentations = 0, convertedPresentations = 0;
    std::atomic<uint32_t> currentScale{1};
    std::atomic<uint32_t> aaSamples{1};
    // The player's anti-aliasing choice (F3): samples per output pixel, on top
    // of the samples the output scale needs to build the larger image.
    uint32_t requestedSamples = 1;
    bool cacheLoaded = false;   // issue 101 (perf): the pipeline cache file is used (not on CPU Vulkan drivers)
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    ps2x::vulkan_cache::PeriodicSave cacheSave;
    // Saved soon after new pipelines appear (5 s checks, file written off this thread), and at exit
    void saveCacheEarly()
    {
        if (cacheLoaded) cacheSave.tick(device, "vulkan-pipelines-renderer.bin");
    }
    uint32_t maxAASamples() const
    {
        // Same device capability predicate used by the pinned renderer.
        if (device.supports_subgroup_size_log2(true, 4, 6)) return 16;
        if (device.supports_subgroup_size_log2(true, 3, 6)) return 8;
        return 4;
    }
    // 2x output reads a 2x2 sample grid, 4x output a 4x4 grid. 1x reads the 2x2 grid too: interlaced frame-mode
    // fields come out at native width and full height (issue 009 v4, paraLLEl-GS patch 0004).
    static uint32_t minSamplesFor(uint32_t scale) { return scale == 4u ? 16u : 4u; }
    uint32_t supportedScale(uint32_t scale) const
    {
        if (scale == 4u && maxAASamples() >= 16u) return 4u;
        return scale >= 2u ? 2u : 1u;
    }
    uint32_t effectiveSamples(uint32_t scale) const
    {
        // Issue 101 (perf): with NEW RENDERER on, paraLLEl-GS's picture is not what the window shows, so it keeps
        // only the samples its output scale needs (anti-aliasing belongs to the new renderer, M3)
        const uint32_t aa = ps2x::native::Scene::drawNative() ? 1u : requestedSamples;
        return std::min(aa * minSamplesFor(scale), maxAASamples());
    }
    void flushIfDirty()
    {
        if (dirty)
        {
            ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::PgsFlush);   // DW5XL-DEBUG issue 109
            gs.flush();
            dirty = false;
        }
    }
    // Caller holds access(). Retire pending readbacks before resetting
    // geometry/history; slots own image and fence until the copy completes.
    void applyOutput(uint32_t scale)
    {
        const uint32_t samples = effectiveSamples(scale);
        if (scale == currentScale.load(std::memory_order_relaxed) &&
            samples == aaSamples.load(std::memory_order_relaxed))
            return;
        gs.flush();
        dirty = false;
        for (auto &slot : scanoutState.slots)
            if (slot.pending && slot.fence)
            {
                ps2x::waittimes::Scope waitScope(ps2x::waittimes::GsFence);   // DW5XL-DEBUG issue 109
                slot.fence->wait();
            }
        scanoutState.reset();
        fieldWeaver.reset();
        gs.set_super_sampling_rate(static_cast<ParallelGS::SuperSampling>(samples), true, true);
        gs.set_smooth_sprites(scale > 1u);   // DW5XL issue 047: 1x stays on the native grid
        aaSamples.store(samples, std::memory_order_relaxed);
        currentScale.store(scale, std::memory_order_relaxed);
        std::fprintf(stderr, "[gs:vulkan] Output=%ux AA=%ux (%u samples)\n", scale, samples / minSamplesFor(scale), samples);
    }

    Impl()
    {
        const char *software = std::getenv("PS2X_ALLOW_SOFTWARE_VULKAN");
        const bool plainDescriptors = software && software[0] == '1';
        ps2x::vkpipe::markRendererThread();   // issue 103 (A4): the renderer's start-up pipelines
        device.set_context(context);
        // Issue 103 step 2: the window's device submits to the same queue: both go through this lock
        {
            auto lockRef = queueLock;
            device.set_queue_lock([lockRef] { lockRef->lock(); }, [lockRef] { lockRef->unlock(); });
        }
        // issue 101 (perf); not on CPU drivers (tests, tools) unless PS2X_PIPELINE_CACHE_DIR names a folder for it
        // (issue 103 A4: first-run and warm-cache replays)
        if (!plainDescriptors || ps2x::vulkan_cache::explicitDir())
        {
            ps2x::vulkan_cache::load(device, "vulkan-pipelines-renderer.bin");
            cacheLoaded = true;
        }
        // Keep enough Granite PerFrame contexts that a multi-flush field + 3-slot
        // async readback ring never wraps and blocks inside per_frame->begin() while
        // holding the GS device mutex.
        device.init_frame_contexts(16);

        ParallelGS::GSOptions opts{};
        opts.dynamic_super_sampling = true;
        const char *scaleEnv = std::getenv("PS2X_GS_SCALE");
        if (const char *aa = std::getenv("PS2X_GS_SSAA"))
        {
            const uint32_t requested = std::strtoul(aa, nullptr, 10);
            if (requested == 1 || requested == 2 || requested == 4 || requested == 8 || requested == 16)
                requestedSamples = requested;
        }
        const uint32_t outputScale = supportedScale(scaleEnv ? std::strtoul(scaleEnv, nullptr, 10) : 1u);
        currentScale.store(outputScale, std::memory_order_relaxed);
        const uint32_t samples = effectiveSamples(outputScale);
        opts.super_sampling = static_cast<ParallelGS::SuperSampling>(samples);
        // Preserve supported sample-aware texture copies, including the game's
        // render-to-display blit; no backbuffer-promotion heuristic is enabled.
        opts.super_sampled_textures = true;
        aaSamples.store(samples, std::memory_order_relaxed);

        if (!gs.init(&device, opts))
            throw std::runtime_error("Vulkan device lacks paraLLEl-GS features");
        gs.set_smooth_sprites(outputScale > 1u);   // DW5XL issue 047: 1x stays on the native grid
        scanout.Initialize(snapshot.data(), vramBytes);
        const auto &gpu = device.get_gpu_properties();
        // DW5XL-DEBUG: PS2X_ALLOW_SOFTWARE_VULKAN=1 lets tools (gsrender, renderer tests) run on a CPU Vulkan driver.
        const char *allowSoftware = std::getenv("PS2X_ALLOW_SOFTWARE_VULKAN");
        if (gpu.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !(allowSoftware && allowSoftware[0] == '1'))
            throw std::runtime_error("software Vulkan devices are not a GPU renderer");
        std::fprintf(stderr, "[gs:vulkan] device=%s vendor=0x%04x device=0x%04x; GPU compute rasterization (AA=%u samples)\n",
            gpu.deviceName, gpu.vendorID, gpu.deviceID, static_cast<unsigned>(opts.super_sampling));
    }
    ~Impl()
    {
        Util::register_thread_index(0);
        ps2x::vkpipe::markRendererThread();   // issue 103 (A4): pipelines built here count for the renderer
        gs.flush(); device.wait_idle();
        cacheSave.finish();
        if (cacheLoaded) ps2x::vulkan_cache::save(device, "vulkan-pipelines-renderer.bin");
        const char *stats = std::getenv("PS2X_STATS");
        if (stats && *stats && *stats != '0')
            std::fprintf(stderr, "[gs:vulkan] draws=%llu GPU scanouts=%llu CPU display conversions=%llu\n",
                static_cast<unsigned long long>(draws), static_cast<unsigned long long>(gpuPresentations),
                static_cast<unsigned long long>(convertedPresentations));
    }

    // flush false: for calls that neither read nor write what queued native draws work on (issue 101 scene pass)
    // keepShown (issue 101 M1): for calls that do not read VRAM (present, flush, finish): the picture the window
    // shows stays on the GPU only.
    // reason (issue 103 A2): who would read the pictures written back (native::Counters::WriteBack)
    // Issue 135 step 7: the thread that holds `mutex` over a run of calls (BeginCalls..EndCalls: the render stream's
    // thread, for one chunk); its calls in between take no lock of their own.
    std::atomic<std::thread::id> callsHolder{};
    bool heldForCalls() const { return callsHolder.load(std::memory_order_relaxed) == std::this_thread::get_id(); }
    std::unique_lock<std::mutex> lockPlain()
    {
        if (heldForCalls()) return std::unique_lock<std::mutex>(mutex, std::defer_lock);
        return std::unique_lock<std::mutex>(mutex);
    }
    std::unique_lock<std::mutex> lockDevice()
    {
        if (heldForCalls()) return std::unique_lock<std::mutex>(mutex, std::defer_lock);   // (thread index set at BeginCalls)
        // EE, VU and presentation callers share this serialized device slot.
        // Granite requires a thread-local index even with one command pool.
        std::unique_lock lock(mutex, std::defer_lock);
        {
            ps2x::waittimes::Scope waitScope(ps2x::waittimes::GsLock);   // DW5XL-DEBUG issue 109
            lock.lock();
        }
        Util::register_thread_index(0);
        ps2x::vkpipe::markRendererThread();   // issue 103 (A4): pipelines built here count for the renderer
        return lock;
    }
    std::unique_lock<std::mutex> access(bool flush = true, bool keepShown = false,
                                        uint32_t reason = ps2x::native::Counters::WbOther)
    {
        auto lock = lockDevice();
        handOverPlain();   // issue 109 step 4b: collected triangles come before anything else
        if (flush) syncNative(keepShown, reason);   // issue 101: queued native draws and their pictures come before anything else
        return lock;
    }
    // Issue 109 step 4b: consecutive plain triangles whose whole state is the same are collected here and given to the
    // native renderer together, so its per-draw checks (state, texture, pages, queue) run once per run instead of once
    // per triangle. Every other call into the backend hands the run over first (access(), and the calls that lock the
    // device themselves), so the renderer gets the same draws in the same order. Only triangles, strips and fans are
    // collected: sprites, lines and points (clears, picture copies) and the game's blob-shadow fans are judged one by
    // one in addPrims and stay single. A run the renderer refuses goes back one triangle at a time, as before.
    static std::atomic<bool> &plainRunsOn()
    {
        static std::atomic<bool> on{[] { const char *v = std::getenv("PS2X_PLAIN_RUNS"); return !(v && *v == '0'); }()};
        return on;
    }
    static constexpr size_t kPlainRunMax = 1024;
    std::vector<GSPrimitiveBatch> plainRun, plainRunSpare;
    static bool collectable(const GSPrimitiveBatch &b)
    {
        const GSDrawState &s = b.state;
        const unsigned type = s.prim.type;
        if (type != GS_PRIM_TRIANGLE && type != GS_PRIM_TRISTRIP && type != GS_PRIM_TRIFAN) return false;
        if (b.vertexCount != 3u) return false;
        if (type == GS_PRIM_TRIFAN && !s.prim.tme && s.prim.abe && (s.context.alpha & 0xFFu) == 0x44u) return false;   // blob shadows
        return true;
    }
    bool collectPlain(const GSPrimitiveBatch &b)
    {
        if (!plainRunsOn().load(std::memory_order_relaxed) || !collectable(b) || !ps2x::native::Scene::drawNative())
            return false;
        if (!plainRun.empty() &&
            (plainRun.size() >= kPlainRunMax || std::memcmp(&plainRun.front().state, &b.state, sizeof(GSDrawState)) != 0))
            handOverPlain();
        plainRun.push_back(b);
        return true;
    }
    void handOverPlain()
    {
        if (plainRun.empty()) return;
        Util::register_thread_index(0);
        std::swap(plainRun, plainRunSpare);   // (what it calls may come back here: the run is taken out first)
        std::vector<GSPrimitiveBatch> &run = plainRunSpare;
        if (run.size() == 1 || !submitPlainRun(run.data(), run.size()))
            for (const GSPrimitiveBatch &b : run) submitOne(b);
        run.clear();
    }
    bool submitPlainRun(const GSPrimitiveBatch *prims, size_t count)
    {
        using Add = ps2x::gs::NativeRenderer::Add;
        ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::NativeAdd);   // DW5XL-DEBUG issue 109
        if (!nativeReady()) return false;
        // issue 130 step 1: collectPlain compared every state of the run byte for byte with the first's
        Add r = native->add(prims, count, textures.get(), true);
        for (int retry = 0; r == Add::Flush && retry < 4; ++retry)
        {
            flushNative();
            r = native->add(prims, count, textures.get(), true);
        }
        if (r != Add::Ok) return false;   // (one by one then, as before)
        ps2x::native::counters().plain += count;
        ++ps2x::native::counters().plainRuns;
        if (textures) { ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::TexMemory); textures->memory().noteDraw(prims[0].state); }
        nativeStats();
        return true;
    }
    // one primitive the way Submit drew it before step 4b: natively, else by paraLLEl-GS after the queue
    void submitOne(const GSPrimitiveBatch &b)
    {
        if (submitPlainNative(b)) return;   // issue 101: the scene pass
        ps2x::native::counters().endReason = 2u;
        syncNative(false, ps2x::native::Counters::WbGsDraw);
        if (native) native->drawnElsewhere(b);   // issue 101 M1: our pictures there read VRAM again
        submit(b);
    }
    // Issue 101 (PS2X_NATIVE_SCENE=2): natively drawn VU1 batches, queued while they come one after another.
    std::unique_ptr<ps2x::gs::NativeRenderer> native;
    // Issue 101 M1: the window shows the native renderer's high-resolution picture of the displayed buffer
    VulkanGsPictureSource pictureSource = [this](uint32_t fbp, uint32_t fbw, uint32_t psm, uint32_t width,
                                                 uint32_t height, float &shownX, float &shownY) -> Vulkan::ImageHandle {
        if (!native || !ps2x::native::Scene::drawNative()) return {};
        float kx = 1.0f, ky = 1.0f;   // the RESOLUTION setting for this display's size (drawn at from now on)
        ps2x::native::Scene::pictureScale(width, height, kx, ky);
        native->setScale(kx, ky);
        return native->displayPicture(fbp, fbw, psm, width, height, shownX, shownY);
    };
    // Issue 101 (perf): the scanout reads this display buffer from VRAM: a newer picture goes there first
    VulkanGsVramReader vramReader = [this](uint32_t fbp, uint32_t fbw, uint32_t psm, uint32_t width, uint32_t height) {
        if (native) native->writeBackDisplay(gs, fbp, fbw, psm, width, height);
    };
    void flushNative()
    {
        if (native && native->pending())
        {
            ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::NativeFlush);   // DW5XL-DEBUG issue 109
            native->flush(gs);
            dirty = true;
        }
    }
    // Issue 101 M1: the queue drawn and every high-resolution picture newer than VRAM written back (before
    // paraLLEl-GS draws, reads VRAM or shows it)
    void syncNative(bool keepShown = false, uint32_t reason = ps2x::native::Counters::WbOther)
    {
        flushNative();
        // Issue 101 (perf, 2026-12-15): present, flush and finish read no VRAM: pictures stay on the GPU. Before,
        // every such call wrote back every newer picture (about 300 full-resolution write-backs a second in the
        // owner's log); the display buffer is written back by the present itself when the window reads it from VRAM.
        if (keepShown) return;
        if (native && native->hasNewerPictures())
        {
            ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::NativeWriteBack);   // DW5XL-DEBUG issue 109
            native->writeBack(gs, keepShown, reason);
            dirty = true;
        }
    }
    bool nativeReady()
    {
        if (!ps2x::native::Scene::drawNative()) return false;
        ensureTextures();
        if (!native)
        {
            native = std::make_unique<ps2x::gs::NativeRenderer>(device);
            // issue 132: the draw states met, kept with the pipeline cache (where it is kept)
            if (cacheLoaded) native->setPipelineKeyFile(ps2x::vulkan_cache::path("vulkan-pipelines-keys.txt"));
        }
        return true;
    }
    void nativeStats()
    {
        static const bool s_stats = [] { const char *v = std::getenv("PS2X_STATS"); return v && *v && *v != '0'; }();
        const auto &st = native->stats();
        if (s_stats && st.draws % 100000u == 1u)
            std::fprintf(stderr, "[native] draws=%llu groups=%llu runs=%llu drawCalls=%llu triangles=%llu refused=%llu\n",
                         static_cast<unsigned long long>(st.draws), static_cast<unsigned long long>(st.groups),
                         static_cast<unsigned long long>(st.runs), static_cast<unsigned long long>(st.drawCalls),
                         static_cast<unsigned long long>(st.triangles), static_cast<unsigned long long>(st.refused));
    }
    // A decoded VU1 batch (with its 3D mesh). false: its triangles come again through Submit.
    // Issue 133 (STAGE GROUND FULL): with a stage ground known, the game's ground runs (Kind::Terrain) are left out;
    // at the first grid patch (layout 1 or 2) of each game frame the stage's ground is drawn instead, with that
    // patch's camera and draw state. A frame whose ground runs were all left out before any grid patch came draws
    // no ground (counted: stageGroundNoTemplate).
    struct StageGroundFrame
    {
        uint64_t key = ~0ull;
        bool drawn = false, leftOut = false;
        ps2x::native::StageGroundFog fog;
        std::vector<GSNativeDraw> draws;
        std::vector<ps2x::native::GroundJobGroup> nearGroups;   // issue 138
        // DW5XL-DEBUG issue 133 criterion 5: the frame's game ground triangles (into the template's buffer), compared
        // with ours when the frame ends
        std::vector<std::array<GSVertex, 3>> game;
        GSDrawState state{};
        float za = 0.0f, zb = 0.0f;
        uint64_t frames = 0;
    } stageGroundFrame;
    static bool stageGroundCompare()
    {
        static const bool on = [] { const char *v = std::getenv("PS2X_STAGE_GROUND_COMPARE"); return v && *v && *v != '0'; }();
        return on;
    }
    void stageGroundCompareFrame()   // DW5XL-DEBUG issue 133
    {
        auto &f = stageGroundFrame;
        auto &n = ps2x::native::counters();
        if (f.drawn && !f.game.empty() && !f.draws.empty() && f.frames++ % 10 == 0)
        {
            ps2x::native::StageGroundCompare r;
            static const char *dumpDir = std::getenv("PS2X_STAGE_GROUND_COMPARE_DUMP");   // a folder for the pictures
            const uint64_t next = n.stageGroundCompared.load() + 1;
            const bool dump = dumpDir && *dumpDir && (next <= 20 || next % 50 == 0);
            std::vector<uint8_t> pic;
            int pw = 0, ph = 0;
            ps2x::native::compareStageGround(f.game, f.draws, f.state, f.za, f.zb, r, dump ? &pic : nullptr, &pw, &ph);
            if (dump && pw > 0)
            {
                char path[1024];
                std::snprintf(path, sizeof(path), "%s/compare_%04llu.ppm", dumpDir, (unsigned long long)next);
                if (FILE *fp = std::fopen(path, "wb"))
                {
                    std::fprintf(fp, "P6\n%d %d\n255\n", pw, ph);
                    std::fwrite(pic.data(), 1, pic.size(), fp);
                    std::fclose(fp);
                }
            }
            ++n.stageGroundCompared;
            n.stageGroundGamePixels += r.gamePixels;
            n.stageGroundCovered += r.covered;
            n.stageGroundDepthOk += r.depthOk;
            const uint64_t c = n.stageGroundCompared.load();
            if (c <= 20 || c % 50 == 0)
                std::fprintf(stderr, "[stage:compare] frame %llu: game %llu px, covered %.3f %%, depth within 0.5 %% %.3f %%, worst %.2f %%\n",
                             (unsigned long long)c, (unsigned long long)r.gamePixels,
                             r.gamePixels ? 100.0 * double(r.covered) / double(r.gamePixels) : 0.0,
                             r.covered ? 100.0 * double(r.depthOk) / double(r.covered) : 0.0, 100.0 * r.worstRel);
        }
        f.game.clear();
    }
    // Issue 142 (one depth): the game's far terrain (a coarse copy of the stage's ground, drawn with the far camera
    // before the depth reset) is left out: the full stage ground is drawn to the stage's edge instead. Its runs are
    // known by their model keys (FarGround::runKeys[0]); their fog (GS fog against view depth, linear with a floor)
    // is kept for our far ground.
    struct FarFog { bool known = false; float a = 255.0f, b = 0.0f, floor = 64.0f; } stageFarFog;
    bool farTerrainTakes(const GSNativeDraw &draw)
    {
        if (!ps2x::native::Scene::oneDepth() || !ps2x::native::Scene::stageGroundFull() || !draw.mesh ||
            draw.mesh->kind != ps2x::native::Kind::Terrain || draw.mesh->groundLayout != 0 || !ps2x::native::stageGround())
            return false;
        const auto farGround = ps2x::native::stageFarGround();
        if (!farGround || !std::binary_search(farGround->runKeys[0].begin(), farGround->runKeys[0].end(), draw.mesh->modelKey))
            return false;
        if (draw.compact)
        {
            GSNativeDraw whole = draw;
            whole.expand();
            return whole.triangles.empty() ? true : farTerrainTakes(whole);
        }
        // the fog fit: over the run's vertices above the floor and below full
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        uint8_t low = 255;
        for (size_t t = 0; t < draw.triangles.size() && t < draw.meshIndex.size(); ++t)
            for (int k = 0; k < 3; ++k)
            {
                const uint16_t mi = draw.meshIndex[t][size_t(k)];
                if (mi >= draw.mesh->vertices.size()) continue;
                const double z = draw.mesh->vertices[mi].pos[2], f = draw.triangles[t].vertices[size_t(k)].fog;
                low = std::min(low, draw.triangles[t].vertices[size_t(k)].fog);
                if (f <= double(stageFarFog.floor) + 1.0 || f >= 254.0) continue;
                n += 1; sx += z; sy += f; sxx += z * z; sxy += z * f;
            }
        const double det = n * sxx - sx * sx;
        if (n >= 8 && det > 1e-3 * n * sxx)
        {
            stageFarFog.b = float((n * sxy - sx * sy) / det);
            stageFarFog.a = float((sy - double(stageFarFog.b) * sx) / n);
            stageFarFog.known = stageFarFog.b < 0.0f;
        }
        if (low < stageFarFog.floor) stageFarFog.floor = low;
        ++ps2x::native::counters().farTerrainLeftOut;
        return true;
    }
    bool stageGroundTakes(const GSNativeDraw &draw)
    {
        if (farTerrainTakes(draw)) return true;
        // only the near layer's ground patches (layouts 1-4): the far view's terrain (layout 0, its own projection, drawn
        // before the game's depth reset) stays the game's
        if (!draw.mesh || draw.mesh->kind != ps2x::native::Kind::Terrain || draw.mesh->groundLayout == 0 ||
            !ps2x::native::Scene::stageGroundFull())
            return false;
        const auto ground = ps2x::native::stageGround();
        if (!ground)
            return false;
        if (draw.compact)   // issue 135 step 3: this reads whole triangles
        {
            GSNativeDraw whole = draw;
            whole.expand();
            return whole.triangles.empty() ? false : stageGroundTakes(whole);
        }
        auto &f = stageGroundFrame;
        auto &n = ps2x::native::counters();
        const uint64_t ends = ps2x::native::gameFramesEnded();
        const uint64_t key = ends ? ends : (draw.mesh->field | 1ull << 63);
        if (key != f.key)
        {
            if (f.leftOut && !f.drawn) ++n.stageGroundNoTemplate;
            if (stageGroundCompare()) stageGroundCompareFrame();
            f.key = key;
            f.drawn = f.leftOut = false;
        }
        {   // DW5XL-DEBUG issue 133: PS2X_STAGE_GROUND_TRACE=N: every ground draw of game frames N and N+1 (counted from the
            // first frame with a known ground), to see the frame's layers
            static const long traceFrame = [] { const char *v = std::getenv("PS2X_STAGE_GROUND_TRACE"); return v ? std::atol(v) : 0L; }();
            static uint64_t firstKey = 0;
            if (!firstKey) firstKey = key;
            const long index = long(key - firstKey);
            if (traceFrame > 0 && index >= traceFrame && index < traceFrame + 2)
            {
                const auto &st = draw.triangles.front().state;
                const auto &cam = draw.mesh->camera;
                std::fprintf(stderr, "[stage:trace] frame %ld seq %u layout %u tris %zu cam fx %.1f fy %.1f cx %.1f cy %.1f za %.2f zb %.0f "
                             "scissor %u-%u x %u-%u ofs %u,%u fbp %u zbp %u test %llx fge %d fog %u template %d\n",
                             index, draw.mesh->sequence, unsigned(draw.mesh->groundLayout), draw.triangles.size(), cam.fx, cam.fy,
                             cam.cx, cam.cy, cam.za, cam.zb, st.context.scissor.x0, st.context.scissor.x1, st.context.scissor.y0,
                             st.context.scissor.y1, st.context.xyoffset.ofx / 16u, st.context.xyoffset.ofy / 16u, st.context.frame.fbp,
                             st.context.zbuf.zbp, (unsigned long long)st.context.test, int(st.prim.fge),
                             unsigned(draw.triangles.front().vertices[0].fog),
                             int(!f.drawn && (draw.mesh->groundLayout == 1 || draw.mesh->groundLayout == 2)));
            }
        }
        f.leftOut = true;
        ++n.stageGroundLeftOut;
        {   // DW5XL-DEBUG issue 133 (cost): what the game's ground would have covered
            double area = 0.0;
            for (const GSPrimitiveBatch &t : draw.triangles) area += ps2x::native::triangleScreenArea(t.state, t.vertices.data());
            n.stageGroundGameArea += uint64_t(area);
        }
        if (stageGroundCompare())   // DW5XL-DEBUG issue 133: the game's ground into the same buffer, for the comparison
            for (const GSPrimitiveBatch &t : draw.triangles)
                if (t.state.context.frame.fbp == draw.triangles.front().state.context.frame.fbp)
                    f.game.push_back(t.vertices);
        if (!f.drawn && (draw.mesh->groundLayout == 1 || draw.mesh->groundLayout == 2))
        {
            f.drawn = true;
            ps2x::native::StageGroundStats st;
            const auto t0 = std::chrono::steady_clock::now();
            // issue 138: with the fine near ground on, the cells near the eye come back as GPU jobs
            const bool nearOn = ps2x::native::groundNear();
            ps2x::native::StageGroundOptions gopt;
            gopt.rawColor = ps2x::native::Scene::perPixelLighting() && draw.triangles.front().state.prim.iip;
            gopt.traced = ps2x::native::Scene::rayTraced(ps2x::native::Scene::RtAll);
            if (ps2x::native::Scene::oneDepth())   // issue 142: to the stage's edge, with the far view's fog far away
            {
                gopt.toEdge = true;
                gopt.farFogKnown = stageFarFog.known;
                gopt.farFog[0] = stageFarFog.a; gopt.farFog[1] = stageFarFog.b; gopt.farFog[2] = stageFarFog.floor;
            }
            {   // issue 141: which pairs of floor textures can be mixed (asked once per pair a frame)
                auto asked = std::make_shared<std::map<std::pair<uint64_t, uint64_t>, bool>>();
                const GSTexaReg texa = draw.triangles.front().state.texa;
                gopt.mixable = [this, asked, texa](const ps2x::native::StageGroundRegs &own, const ps2x::native::StageGroundRegs &other) {
                    const auto [it, fresh] = asked->try_emplace({own.tex0, other.tex0}, false);
                    if (fresh) it->second = native->groundMixable(textures.get(), own.tex0, own.clamp, other.tex0, other.clamp, texa);
                    return it->second;
                };
            }
            // issue 146: one pass from the weight map, when the stage has one and its textures have materials
            gopt.splat = native->groundSplatState(textures.get(), *ground, draw.triangles.front().state.texa, gopt.splatRegs);
            const bool built = ps2x::native::buildStageGroundDraws(*ground, draw, f.fog, f.draws, st, gopt, nearOn ? &f.nearGroups : nullptr);
            f.state = draw.triangles.front().state;
            f.za = draw.mesh->camera.za;
            f.zb = draw.mesh->camera.zb;
            n.stageGroundBuildNs += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            for (int k = 0; k < 3; ++k) n.stageGroundArea[k] += uint64_t(st.area[k]);
            if (built)
            {
                ++n.stageGroundFrames;
                n.stageGroundChunks += st.chunks;
                n.stageGroundTriangles += st.triangles;
                for (const GSNativeDraw &d : f.draws)
                    addNative(d);
                if (nearOn)
                {
                    using Add = ps2x::gs::NativeRenderer::Add;
                    n.groundNearCells += st.nearCells;
                    n.groundNearTriangles += st.nearTriangles;
                    {   // DW5XL-DEBUG issue 141: coarse triangles drawn with a second material mixed in, every 600 frames
                        n.groundBorderTriangles += st.mixedTriangles;
                        if ((n.groundNearFrames.load() + 1u) % 600u == 0u)
                        {
                            std::fprintf(stderr, "[ground:mix] frames %llu: coarse triangles with two materials %.1f a frame\n",
                                         (unsigned long long)(n.groundNearFrames.load() + 1u),
                                         double(n.groundBorderTriangles.load()) / double(n.groundNearFrames.load() + 1u));
                            if (ps2x::native::Scene::oneDepth())   // DW5XL-DEBUG issue 142
                                std::fprintf(stderr, "[depth:one] frames %llu: depth resets not drawn %llu, far terrain runs left out %llu, "
                                             "far fog %s %.1f %+.5f * depth, floor %.0f\n",
                                             (unsigned long long)(n.groundNearFrames.load() + 1u),
                                             (unsigned long long)n.depthResetsSkipped.load(), (unsigned long long)n.farTerrainLeftOut.load(),
                                             stageFarFog.known ? "fitted" : "not fitted", double(stageFarFog.a), double(stageFarFog.b),
                                             double(stageFarFog.floor));
                        }
                    }
                    // DW5XL-DEBUG issue 138: the fine ground's size, every 600 frames
                    if (++n.groundNearFrames % 600u == 0u)
                        std::fprintf(stderr, "[ground:near] frames %llu: cells %.1f, triangles %.0f a frame\n",
                                     (unsigned long long)n.groundNearFrames.load(),
                                     double(n.groundNearCells.load()) / double(n.groundNearFrames.load()),
                                     double(n.groundNearTriangles.load()) / double(n.groundNearFrames.load()));
                    for (ps2x::native::GroundJobGroup &g : f.nearGroups)
                    {
                        Add r = native->addGround(*g.look, *g.state, g.base, g.jobs, g.vertices, g.indices, textures.get());
                        for (int retry = 0; r == Add::Flush && retry < 4; ++retry)
                        {
                            flushNative();
                            r = native->addGround(*g.look, *g.state, g.base, g.jobs, g.vertices, g.indices, textures.get());
                        }
                        if (r == Add::Ok && textures) textures->memory().noteDraw(*g.state);
                    }
                }
            }
        }
        return true;
    }
    // Issue 136 M2 (STAGE OBJECTS FULL): the stage's objects from the stage file, drawn at the frame's first grid ground
    // patch (after the ground: the patch itself, or the stage ground drawn from it) with its camera and transform; the
    // game's runs of the same models are left out. The object programs' look (draw state, colour factors, the light)
    // comes from the game's own runs as they pass, before they are left out.
    struct ObjectsFrame
    {
        uint64_t key = ~0ull;
        ps2x::native::StageObjectsLooks looks;
        float stageToView[3][4] = {};
        bool viewKnown = false;
        float nearZa = 0.0f;
        std::vector<ps2x::native::ObjectDrawGroup> groups;
        // DW5XL-DEBUG compare (PS2X_STAGE_OBJECTS_COMPARE=1): this frame's left-out game triangles and our jobs'
        std::vector<std::array<GSVertex, 3>> game;
        std::vector<GSNativeDraw> ours;
        // owner 2026-12-17: depth object against the same object: the left-out runs' model-to-view transforms, and our
        // jobs' triangles with theirs (only jobs matching a game transform are compared)
        std::vector<std::array<float, 12>> gameXforms;
        struct OurJob { std::array<float, 12> m; GSDrawState state; std::vector<std::array<GSVertex, 3>> tris; };
        std::vector<OurJob> oursJobs;
        GSDrawState state{};
        float za = 0.0f, zb = 0.0f;
        bool comparing = false;    // this game frame's left-out runs are collected
        bool oursReady = false;    // and ours were built
        uint64_t compareKey = ~0ull;
        uint64_t frames = 0;
    } objectsFrame;
    static bool stageObjectsCompare()
    {
        static const bool on = [] { const char *v = std::getenv("PS2X_STAGE_OBJECTS_COMPARE"); return v && *v && *v != '0'; }();
        return on;
    }
    void stageObjectsCompareFrame()   // DW5XL-DEBUG issue 136 criterion 3
    {
        auto &f = objectsFrame;
        auto &n = ps2x::native::counters();
        if (f.comparing && !f.game.empty())
        {
            ps2x::native::StageGroundCompare r;
            static const char *dumpDir = std::getenv("PS2X_STAGE_OBJECTS_COMPARE_DUMP");
            const uint64_t next = n.objectCompared.load() + 1;
            const bool dump = dumpDir && *dumpDir && (next <= 20 || next % 50 == 0);
            std::vector<uint8_t> pic;
            int pw = 0, ph = 0;
            // ours: the jobs whose model-to-view equals a left-out run's (the same placement), within 0.1 %
            f.ours.clear();
            for (const auto &j : f.oursJobs)
            {
                bool same = false;
                for (const auto &g : f.gameXforms)
                {
                    double scale = 1e-9, d = 0.0;
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 4; ++c)
                        {
                            const double a = g[size_t(r * 4 + c)], b = j.m[size_t(r * 4 + c)];
                            if (c < 3) { scale = std::max(scale, std::fabs(a)); d = std::max(d, std::fabs(a - b)); }
                            else d = std::max(d, std::fabs(a - b) / std::max(1.0, std::sqrt(double(g[3]) * g[3] + double(g[7]) * g[7] + double(g[11]) * g[11])) * scale);
                        }
                    if (d <= 0.001 * scale) { same = true; break; }
                }
                if (!same) continue;
                GSNativeDraw ours;
                for (const auto &t : j.tris)
                {
                    GSPrimitiveBatch pb;
                    pb.vertexCount = 3;
                    pb.state = j.state;
                    pb.vertices = t;
                    ours.triangles.push_back(pb);
                }
                f.ours.push_back(std::move(ours));
            }
            ps2x::native::compareStageGround(f.game, f.ours, f.state, f.za, f.zb, r, dump ? &pic : nullptr, &pw, &ph);
            if (dump && pw > 0)
            {
                char path[1024];
                std::snprintf(path, sizeof(path), "%s/objects_%04llu.ppm", dumpDir, (unsigned long long)next);
                if (FILE *fp = std::fopen(path, "wb"))
                {
                    std::fprintf(fp, "P6\n%d %d\n255\n", pw, ph);
                    std::fwrite(pic.data(), 1, pic.size(), fp);
                    std::fclose(fp);
                }
            }
            ++n.objectCompared;
            n.objectGamePixels += r.gamePixels;
            n.objectCovered += r.covered;
            n.objectDepthOk += r.depthOk;
            const uint64_t c = n.objectCompared.load();
            if (c <= 20 || c % 50 == 0)
                std::fprintf(stderr, "[objects:compare] frame %llu: game %llu px, covered %.3f %%, depth within 0.5 %% %.3f %%, worst %.2f %%\n",
                             (unsigned long long)c, (unsigned long long)r.gamePixels,
                             r.gamePixels ? 100.0 * double(r.covered) / double(r.gamePixels) : 0.0,
                             r.covered ? 100.0 * double(r.depthOk) / double(r.covered) : 0.0, 100.0 * r.worstRel);
        }
        f.game.clear();
        f.ours.clear();
        f.gameXforms.clear();
        f.oursJobs.clear();
        f.comparing = false;
        f.oursReady = false;
    }
    // DW5XL-DEBUG compare: a game frame is compared whole (the runs drawn before its ground patch too: the walls), from
    // one frame record to the next; without records from one ground patch to the next
    void stageObjectsCompareKey(uint64_t key)
    {
        auto &f = objectsFrame;
        if (key == f.compareKey) return;
        f.compareKey = key;
        if (f.comparing && f.oursReady) stageObjectsCompareFrame();
        f.game.clear();
        f.ours.clear();
        f.gameXforms.clear();
        f.oursJobs.clear();
        f.oursReady = false;
        f.comparing = ps2x::native::Scene::stageObjectsFull() && f.frames++ % 10 == 0;
    }
    bool stageObjectsTakes(const GSNativeDraw &draw)
    {
        if (!draw.mesh || (draw.mesh->kind != ps2x::native::Kind::Prop && draw.mesh->kind != ps2x::native::Kind::Building))
            return false;
        auto &f = objectsFrame;
        // only the near layer's runs: the far view (its own camera, za about -60 against the near layer's -250..-470,
        // drawn before the game's depth reset) stays the game's, as 133's far terrain; the look comes from the near layer
        if (!f.viewKnown || std::fabs(draw.mesh->camera.za - f.nearZa) > 0.01f * std::fabs(f.nearZa) + 1.0f) return false;
        ps2x::native::noteObjectRun(draw, f.stageToView, f.looks);
        if (!ps2x::native::Scene::stageObjectsFull()) return false;
        const auto objects = ps2x::native::stageObjects();
        if (!objects || !ps2x::native::isStageObjectRun(*objects, draw.mesh->modelKey)) return false;
        ++ps2x::native::counters().objectLeftOut;
        if (stageObjectsCompare() && ps2x::native::gameFramesEnded()) stageObjectsCompareKey(ps2x::native::gameFramesEnded());
        if (f.comparing)
        {
            GSNativeDraw whole = draw;
            if (whole.compact) whole.expand();
            for (const GSPrimitiveBatch &t : whole.triangles)
                if (t.vertexCount == 3) f.game.push_back(t.vertices);
            std::array<float, 12> x;
            std::memcpy(x.data(), draw.mesh->modelToView, sizeof(float) * 12);
            f.gameXforms.push_back(x);
        }
        return true;
    }
    void stageObjectsAtGround(const GSNativeDraw &draw)
    {
        if (!draw.mesh || draw.mesh->kind != ps2x::native::Kind::Terrain ||
            (draw.mesh->groundLayout != 1 && draw.mesh->groundLayout != 2))
            return;
        auto &f = objectsFrame;
        const uint64_t ends = ps2x::native::gameFramesEnded();
        const uint64_t key = ends ? ends : (draw.mesh->field | 1ull << 63);
        if (key == f.key) return;
        if (stageObjectsCompare() && !ps2x::native::gameFramesEnded()) stageObjectsCompareKey(key);
        f.key = key;
        std::memcpy(f.stageToView, draw.mesh->modelToView, sizeof(f.stageToView));
        f.nearZa = draw.mesh->camera.za;   // (the near layer's Z mapping: runs with it are near-layer runs)
        f.viewKnown = true;
        if (!ps2x::native::Scene::stageObjectsFull()) return;
        const auto objects = ps2x::native::stageObjects();
        if (!objects) return;
        auto &n = ps2x::native::counters();
        if (!f.looks.kind[0].known && !f.looks.kind[1].known)
        {
            ++n.objectNoLook;
            return;
        }
        const GSDrawState &ground = draw.firstState();
        const auto t0 = std::chrono::steady_clock::now();
        ps2x::native::StageObjectsStats st;
        ps2x::native::StageObjectsOptions opt;
        {   // the near layer's far plane (GS Z 0 at z = -zb / za): beyond it the game draws in the far view
            const auto &cm = draw.mesh->camera;
            if (cm.za < 0.0f && cm.zb > 0.0f) opt.maxDistance = std::min(opt.maxDistance, -cm.zb / cm.za);
        }
        ps2x::native::buildStageObjectJobs(*objects, *draw.mesh, ground, stageGroundFrame.fog, f.looks, f.groups, st, opt);
        n.objectBuildNs += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        ++n.objectFrames;
        n.objectInstances += st.instances;
        n.objectNear += st.nearLevel;
        n.objectFar += st.farLevel;
        n.objectCulled += st.culled;
        if (stageObjectsCompare() && ends) stageObjectsCompareKey(ends);
        const bool compare = f.comparing && !f.oursReady;
        if (compare)
        {
            f.oursReady = true;
            f.state = ground;
            f.za = draw.mesh->camera.za;
            f.zb = draw.mesh->camera.zb;
        }
        const float (*G)[4] = draw.mesh->modelToView;
        const float gs = std::sqrt(G[0][0] * G[0][0] + G[0][1] * G[0][1] + G[0][2] * G[0][2]);
        using Add = ps2x::gs::NativeRenderer::Add;
        for (ps2x::native::ObjectDrawGroup &g : f.groups)
        {
            const ps2x::native::StageObjectGroup &grp = objects->groups[g.group];
            const int k = grp.lit ? 1 : 0;
            if (!f.looks.state[k]) continue;
            // the object program's state, in this frame's buffer (the game's draw buffers take turns), with the texture
            GSDrawState state = *f.looks.state[k];
            state.context.frame = ground.context.frame;
            state.context.zbuf = ground.context.zbuf;
            state.context.scissor = ground.context.scissor;
            state.context.xyoffset = ground.context.xyoffset;
            ps2x::native::applyObjectGroup(state, grp);
            ps2x::native::Batch look;
            look.kind = grp.lit ? ps2x::native::Kind::Building : ps2x::native::Kind::Prop;
            look.field = draw.mesh->field;
            look.sequence = draw.mesh->sequence;
            look.camera = draw.mesh->camera;
            std::memcpy(look.modelToView, G, sizeof(look.modelToView));
            const auto &lk = f.looks.kind[k];
            for (int r = 0; r < 3; ++r)
            {
                look.ambient[r] = lk.ambient[r];
                look.lightColor[r] = lk.lightColor[r];
                look.maxColor[r] = 255.0f;
                look.light[r] = gs > 0.0f ? (G[r][0] * lk.lightStage[0] + G[r][1] * lk.lightStage[1] + G[r][2] * lk.lightStage[2]) / gs : 0.0f;
            }
            if (compare)   // (our triangles before the renderer sets the jobs' offsets: positions only)
                for (const ps2x::native::ObjectJob &j : g.jobs)
                {
                    ObjectsFrame::OurJob oj;
                    std::memcpy(oj.m.data(), j.m, sizeof(float) * 12);
                    oj.state = state;
                    ps2x::native::objectJobTriangles(*objects, j, oj.tris);
                    f.oursJobs.push_back(std::move(oj));
                }
            Add r = native->addObjects(objects, look.kind, look, state, g.jobs, g.vertices, g.indices, textures.get());
            for (int retry = 0; r == Add::Flush && retry < 4; ++retry)
            {
                flushNative();
                r = native->addObjects(objects, look.kind, look, state, g.jobs, g.vertices, g.indices, textures.get());
            }
            if (r == Add::Ok && textures) textures->memory().noteDraw(state);
        }
    }
    bool submitNative(const GSNativeDraw &draw)
    {
        ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::NativeAdd);   // DW5XL-DEBUG issue 109
        if (!nativeReady()) return false;
        if (stageGroundTakes(draw))
        {
            stageObjectsAtGround(draw);   // issue 136 M2: after the stage ground
            return true;
        }
        if (stageObjectsTakes(draw)) return true;
        const bool ok = addNative(draw);
        stageObjectsAtGround(draw);   // (after the game's patch)
        return ok;
    }
    bool addNative(const GSNativeDraw &draw)
    {
        using Add = ps2x::gs::NativeRenderer::Add;
        Add r = native->add(draw, textures.get());
        for (int retry = 0; r == Add::Flush && retry < 4; ++retry)   // (a draw can need the queue drawn, then a
        {                                                             // picture written back)
            flushNative();
            r = native->add(draw, textures.get());
        }
        if (r != Add::Ok) return false;
        ++ps2x::native::counters().accepted;   // DW5XL-DEBUG issue 101
        if (textures) { ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::TexMemory); textures->memory().noteDraw(draw.firstState()); }
        nativeStats();
        return true;
    }
    // Issue 101 scene pass: any GS triangle or sprite. false: paraLLEl-GS draws it (after the queue).
    bool submitPlainNative(const GSPrimitiveBatch &batch)
    {
        using Add = ps2x::gs::NativeRenderer::Add;
        ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::NativeAdd);   // DW5XL-DEBUG issue 109
        if (!nativeReady()) return false;
        Add r = native->add(batch, textures.get());
        for (int retry = 0; r == Add::Flush && retry < 4; ++retry)
        {
            flushNative();
            r = native->add(batch, textures.get());
        }
        if (r != Add::Ok)
        {
            ++ps2x::native::counters().fallback;
            return false;
        }
        ++ps2x::native::counters().plain;
        if (textures) { ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::TexMemory); textures->memory().noteDraw(batch.state); }
        nativeStats();
        return true;
    }

    void reg(Reg id, uint64_t bits, bool force = false)
    {
        const auto index = static_cast<unsigned>(id);
        if (force || !valid[index] || state[index] != bits)
        {
            gs.write_register(id, bits);
            state[index] = bits;
            valid[index] = true;
            dirty = true;
        }
    }
    void readSnapshot()
    {
        const void *mapped = gs.map_vram_read(0, vramBytes);
        if (!mapped) throw std::runtime_error("Vulkan GS VRAM readback failed");
        std::memcpy(snapshot.data(), mapped, vramBytes);
        dirty = false;
    }
    void submit(const GSPrimitiveBatch &b)
    {
        ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::PgsDraw);   // DW5XL-DEBUG issue 109
        const auto &s = b.state; const auto &c = s.context;
        ensureTextures();
        if (textures) { ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::TexMemory); textures->memory().noteDraw(s); }
        unsigned type = s.prim.type;
        if (type == GS_PRIM_TRISTRIP || type == GS_PRIM_TRIFAN) type = GS_PRIM_TRIANGLE;
        if (type == GS_PRIM_LINESTRIP) type = GS_PRIM_LINE;
        reg(Reg::PRMODECONT, 1);
        reg(Reg::FRAME_1, c.frame.fbp | (uint64_t(c.frame.fbw) << 16) |
            (uint64_t(c.frame.psm) << 24) | (uint64_t(c.frame.fbmsk) << 32));
        reg(Reg::ZBUF_1, c.zbuf.zbp | (uint64_t(c.zbuf.psm & 15) << 24) | (uint64_t(c.zbuf.zmask) << 32));
        reg(Reg::SCISSOR_1, c.scissor.x0 | (uint64_t(c.scissor.x1) << 16) |
            (uint64_t(c.scissor.y0) << 32) | (uint64_t(c.scissor.y1) << 48));
        reg(Reg::XYOFFSET_1, c.xyoffset.ofx | (uint64_t(c.xyoffset.ofy) << 32));
        // Palette events already arrive separately via LoadClut.
        const bool autoMip = (c.tex1 & (1ull << 9)) != 0;
        const bool enteringAutoMip = autoMip && (!valid[unsigned(Reg::TEX1_1)] || !(state[unsigned(Reg::TEX1_1)] & (1ull << 9)));
        reg(Reg::TEX1_1, c.tex1);
        reg(Reg::TEX0_1, tex0Bits(c.tex0, false), enteringAutoMip);
        reg(Reg::CLAMP_1, c.clamp);
        // The current frontend stores explicit MIPTBP writes, but does not
        // materialize MTBA-generated values. Preserve the library's generated
        // mip addresses rather than overwriting them with an absent zero value.
        if (!autoMip || c.miptbp1 != 0) reg(Reg::MIPTBP1_1, c.miptbp1);
        reg(Reg::MIPTBP2_1, c.miptbp2);
        reg(Reg::ALPHA_1, c.alpha); reg(Reg::TEST_1, c.test); reg(Reg::FBA_1, c.fba);
        reg(Reg::TEXCLUT, texclutBits(s.texclut));
        reg(Reg::TEXA, s.texa.ta0 | (uint64_t(s.texa.aem) << 15) | (uint64_t(s.texa.ta1) << 32));
        reg(Reg::FOGCOL, s.fogR | (uint64_t(s.fogG) << 8) | (uint64_t(s.fogB) << 16));
        reg(Reg::PABE, s.pabe); reg(Reg::SCANMSK, s.scanmsk);
        reg(Reg::DIMX, s.dimx); reg(Reg::DTHE, s.dthe); reg(Reg::COLCLAMP, s.colclamp);
        const auto &p = s.prim;
        // Independent frontend batches use list primitives in context zero.
        reg(Reg::PRIM, type | (uint64_t(p.iip) << 3) | (uint64_t(p.tme) << 4) |
            (uint64_t(p.fge) << 5) | (uint64_t(p.abe) << 6) | (uint64_t(p.aa1) << 7) |
            (uint64_t(p.fst) << 8) | (uint64_t(p.fix) << 10), true);
        for (unsigned i = 0; i < b.vertexCount && i < b.vertices.size(); ++i)
        {
            const auto &v = b.vertices[i];
            reg(Reg::RGBAQ, v.r | (uint64_t(v.g) << 8) | (uint64_t(v.b) << 16) |
                (uint64_t(v.a) << 24) | (uint64_t(std::bit_cast<uint32_t>(v.q)) << 32), true);
            reg(Reg::ST, std::bit_cast<uint32_t>(v.s) | (uint64_t(std::bit_cast<uint32_t>(v.t)) << 32), true);
            reg(Reg::UV, v.u | (uint64_t(v.v) << 16), true);
            reg(Reg::FOG, uint64_t(v.fog) << 56, true);
            const auto x = uint16_t(int32_t(std::nearbyint(v.x * 16.0f)));
            const auto y = uint16_t(int32_t(std::nearbyint(v.y * 16.0f)));
            reg(Reg::XYZ2, x | (uint64_t(y) << 16) | (uint64_t(uint32_t(v.z)) << 32), true);
        }
        ++draws;
    }

    void imagePacket(const uint8_t *data, size_t count)
    {
        ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::PgsUpload);   // DW5XL-DEBUG issue 109
        while (count)
        {
            const size_t bytes = std::min<size_t>(count, 0x7fff * 16u);
            const uint64_t qwords = (bytes + 15u) / 16u;
            std::vector<uint8_t> packet(size_t(qwords) * 16u + 16u);
            const uint64_t tag = qwords | (1ull << 15) | (2ull << 58);
            std::memcpy(packet.data(), &tag, 8);
            std::memcpy(packet.data() + 16, data, bytes);
            gs.gif_transfer(2, packet.data(), packet.size());
            dirty = true;
            count -= bytes; data += bytes;
        }
    }
};

GSVulkanBackend::GSVulkanBackend() : m_impl(std::make_unique<Impl>()) {}
GSVulkanBackend::~GSVulkanBackend() = default;
void GSVulkanBackend::Initialize(uint8_t *vram, uint32_t size)
{
    if (!vram || size < vramBytes) throw std::invalid_argument("Vulkan GS needs 4 MiB VRAM");
    auto lock = m_impl->access();
    auto *dst = m_impl->gs.map_vram_write(0, vramBytes);
    if (!dst) throw std::runtime_error("Vulkan GS initial VRAM mapping failed");
    std::memcpy(dst, vram, vramBytes);
    m_impl->gs.end_vram_write(0, vramBytes);
    m_impl->ensureTextures();   // (once a game is known: replays set it before Initialize)
    if (m_impl->textures) m_impl->textures->memory().reset(vram);
    m_impl->gs.reset_context_state(); m_impl->valid.fill(false);
    m_impl->transfer = {}; m_impl->uploadedBytes = 0;
    m_impl->uploadTail.clear(); m_impl->fifo.clear(); m_impl->fifoRead = 0;
    m_impl->transferState = {}; m_impl->transferState.direction = 3;
    m_impl->dirty = true;
    m_impl->initialized = true;
}
void GSVulkanBackend::Reset()
{
    auto lock = m_impl->access();
    m_impl->gs.flush(); m_impl->gs.reset_context_state(); m_impl->valid.fill(false);
    m_impl->dirty = false;
    m_impl->scanoutState.reset();
    m_impl->transferState = {}; m_impl->transferState.direction = 3;
    m_impl->fifo.clear(); m_impl->fifoRead = 0; m_impl->uploadTail.clear();
}
void GSVulkanBackend::Submit(const GSPrimitiveBatch &b)
{
    auto lock = m_impl->lockDevice();
    if (m_impl->collectPlain(b)) return;   // issue 109 step 4b
    m_impl->handOverPlain();
    m_impl->submitOne(b);
}
void GSVulkanBackend::SetPlainRuns(bool on)
{
    Impl::plainRunsOn().store(on);
}
uint64_t GSVulkanBackend::NativeDrawCount() const
{
    auto lock = m_impl->lockPlain();
    m_impl->handOverPlain();
    return m_impl->native ? m_impl->native->stats().draws : 0u;
}
void GSVulkanBackend::BeginCalls()
{
    m_impl->mutex.lock();
    Util::register_thread_index(0);
    ps2x::vkpipe::markRendererThread();
    m_impl->callsHolder.store(std::this_thread::get_id(), std::memory_order_relaxed);
}
void GSVulkanBackend::EndCalls()
{
    m_impl->callsHolder.store(std::thread::id{}, std::memory_order_relaxed);
    m_impl->mutex.unlock();
}
bool GSVulkanBackend::SubmitNative(const GSNativeDraw &draw)
{
    auto lock = m_impl->lockPlain();   // not access(): that would draw the queue on every batch
    if (lock.owns_lock())
    {
        Util::register_thread_index(0);
        ps2x::vkpipe::markRendererThread();   // issue 103 (A4): pipelines built here count for the renderer
    }
    m_impl->handOverPlain();   // issue 109 step 4b
    return m_impl->submitNative(draw);
}
void GSVulkanBackend::BeginCollectedFrame(const GSGameFrame &frame, const std::vector<const GSNativeDraw *> &meshes)
{
    auto lock = m_impl->lockPlain();
    m_impl->handOverPlain();   // issue 109 step 4b
    if (m_impl->native) m_impl->native->beginCollectedFrame(frame, meshes);
}
void GSVulkanBackend::EndCollectedFrame()
{
    auto lock = m_impl->lockPlain();
    m_impl->handOverPlain();   // issue 109 step 4b
    if (m_impl->native) m_impl->native->endCollectedFrame();
}
void GSVulkanBackend::LoadClut(const GSTex0Reg &t, const GSTexClutReg &c)
{
    auto lock = m_impl->access(false);   // registers only: queued native draws read their palettes from VRAM
    ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::PgsRegisters);   // DW5XL-DEBUG issue 109
    ++ps2x::native::counters().clutLoads;   // issue 102 step 0
    m_impl->reg(Reg::TEXCLUT, texclutBits(c)); m_impl->reg(Reg::TEX0_1, tex0Bits(t, true), true);
}
void GSVulkanBackend::BeginTransfer(const GSTransferCommand &c)
{
    auto lock = m_impl->access(false);
    ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::PgsRegisters);   // DW5XL-DEBUG issue 109
    auto &p = *m_impl;
    {
        // issue 102 step 0: transfers by direction and pixel format
        auto &n = ps2x::native::counters();
        ++n.transfers[std::min<uint32_t>(c.direction, 2u)];
        const uint32_t psm = c.direction == 1 ? c.bitbltbuf.spsm : c.bitbltbuf.dpsm;
        const uint32_t kind = psm == 0x00 ? 0u : psm == 0x01 ? 1u : (psm == 0x02 || psm == 0x0A) ? 2u
                            : (psm == 0x13 || psm == 0x1B) ? 3u : (psm == 0x14 || psm == 0x24 || psm == 0x2C) ? 4u : 5u;
        ++n.transferFormats[kind];
    }
    // Issue 101: an upload ends the queued native draws only when it changes what they read or draw into
    if (p.native && p.native->pending() && (c.direction != 0 || p.native->readsTransferTarget(c))) { ps2x::native::counters().endReason = 3u; p.flushNative(); }
    // Issue 101 M1: a read of VRAM sees the high-resolution pictures; an upload into one makes it read VRAM again
    if (p.native && c.direction != 0)
    {
        p.syncNative(false, c.direction == 1 ? ps2x::native::Counters::WbTransferRead : ps2x::native::Counters::WbLocalCopy);
        if (c.direction == 2) { ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::NativeWriteBack); p.native->uploadInto(p.gs, c); }   // a local copy changes its destination like an upload
    }
    else if (p.native) { ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::NativeWriteBack); p.native->uploadInto(p.gs, c); p.dirty = true; }
    p.transfer = c; p.transferState = {}; p.transferState.direction = c.direction;
    p.ensureTextures();
    if (p.textures) { ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::TexUpload); p.textures->memory().beginTransfer(c); }
    p.transferState.totalPixels = uint32_t(c.trxreg.rrw) * c.trxreg.rrh;
    p.transferState.x = c.trxpos.dsax; p.transferState.y = c.trxpos.dsay;
    p.uploadedBytes = 0; p.uploadTail.clear(); p.fifo.clear(); p.fifoRead = 0;
    const auto &b = c.bitbltbuf; const auto &pos = c.trxpos;
    p.reg(Reg::BITBLTBUF, b.sbp | (uint64_t(b.sbw) << 16) | (uint64_t(b.spsm) << 24) |
        (uint64_t(b.dbp) << 32) | (uint64_t(b.dbw) << 48) | (uint64_t(b.dpsm) << 56), true);
    p.reg(Reg::TRXPOS, pos.ssax | (uint64_t(pos.ssay) << 16) | (uint64_t(pos.dsax) << 32) |
        (uint64_t(pos.dsay) << 48) | (uint64_t(pos.dir) << 59), true);
    p.reg(Reg::TRXREG, c.trxreg.rrw | (uint64_t(c.trxreg.rrh) << 32), true);
    p.reg(Reg::TRXDIR, c.direction, true);
    if (c.direction == 1)
    {
        const size_t bytes = (size_t(p.transferState.totalPixels) * transferBits(b.spsm) + 7u) / 8u;
        p.fifo.resize((bytes + 15u) & ~size_t(15u));
        if (!p.fifo.empty()) { ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::PgsUpload); p.gs.read_transfer_fifo(p.fifo.data(), uint32_t(p.fifo.size() / 16)); }
        p.fifo.resize(bytes); p.transferState.localToHostPendingBytes = bytes;
        p.transferState.copiedPixels = p.transferState.totalPixels;
        p.transferState.direction = 3;
    }
    else if (c.direction == 2) { p.transferState.copiedPixels = p.transferState.totalPixels; p.transferState.direction = 3; }
}
void GSVulkanBackend::UploadImage(const uint8_t *data, uint32_t bytes)
{
    if (!data || !bytes) return;
    auto lock = m_impl->access(false); auto &p = *m_impl;
    if (p.native && p.native->pending() && (p.transferState.direction != 0 || p.native->readsTransferTarget(p.transfer))) { ps2x::native::counters().endReason = 3u; p.flushNative(); }
    if (p.transferState.direction != 0 || !p.transferState.totalPixels) return;
    const uint32_t bits = transferBits(p.transfer.bitbltbuf.dpsm);
    if (!bits || !p.transfer.trxreg.rrw) return;
    if (p.textures) { ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::TexUpload); p.textures->memory().upload(data, bytes); }
    p.uploadTail.insert(p.uploadTail.end(), data, data + bytes); p.uploadedBytes += bytes;
    p.transferState.copiedPixels = uint32_t(std::min<uint64_t>(p.transferState.totalPixels, p.uploadedBytes * 8u / bits));
    const bool complete = p.transferState.copiedPixels == p.transferState.totalPixels;
    const size_t emit = complete ? p.uploadTail.size() : p.uploadTail.size() & ~size_t(15);
    if (emit) { p.imagePacket(p.uploadTail.data(), emit); p.uploadTail.erase(p.uploadTail.begin(), p.uploadTail.begin() + emit); }
    const uint32_t position = complete ? ((p.transferState.copiedPixels - 1u) / (bits == 4 ? 2u : 1u)) * (bits == 4 ? 2u : 1u) : p.transferState.copiedPixels;
    p.transferState.x = p.transfer.trxpos.dsax + position % p.transfer.trxreg.rrw;
    p.transferState.y = p.transfer.trxpos.dsay + position / p.transfer.trxreg.rrw;
    if (complete) { p.transferState.direction = 3; p.transferState.totalPixels = 0; }
}
void GSVulkanBackend::Flush() { auto lock = m_impl->access(true, true); m_impl->flushIfDirty(); }
void GSVulkanBackend::TextureFlush() { auto lock = m_impl->access(false); ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::PgsRegisters); m_impl->reg(Reg::TEXFLUSH, 0, true); }
void GSVulkanBackend::Sync(GSSyncReason reason)
{
    // (a finish or present sync reads no VRAM: the shown picture stays on the GPU; readbacks write it back)
    auto lock = m_impl->access(true, reason == GSSyncReason::Finish || reason == GSSyncReason::Presentation); m_impl->flushIfDirty();
    if (reason == GSSyncReason::Reset) m_impl->device.wait_idle();
}
void GSVulkanBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    auto lock = m_impl->access(true, false, ps2x::native::Counters::WbCpuRead); ++ps2x::native::counters().cpuVramReads; m_impl->readSnapshot(); out = m_impl->snapshot;
}
uint32_t GSVulkanBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    auto lock = m_impl->access(true, false, ps2x::native::Counters::WbCpuRead); ++ps2x::native::counters().cpuVramReads; m_impl->readSnapshot(); return m_impl->scanout.ReadVram(psm, base, bw, x, y);
}
void GSVulkanBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    auto lock = m_impl->access(true, false, ps2x::native::Counters::WbCpuRead); auto &p = *m_impl; p.readSnapshot();
    p.scanout.WriteVram(psm, base, bw, x, y, value);
    auto *mapped = p.gs.map_vram_write(0, vramBytes); std::memcpy(mapped, p.snapshot.data(), vramBytes);
    p.gs.end_vram_write(0, vramBytes);
    p.dirty = true;
    if (p.native) p.native->invalidatePages(std::bitset<512>().set());   // issue 101 M1: VRAM rewritten
}
GSTransferSnapshot GSVulkanBackend::GetTransferSnapshot() const
{
    auto lock = m_impl->access(false); return m_impl->transferState;   // (status only: no VRAM read, issue 103 A2)
}
uint32_t GSVulkanBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    if (!dst || !maxBytes) return 0;
    auto lock = m_impl->access(false); auto &p = *m_impl;   // (the bytes were read at BeginTransfer, issue 103 A2)
    const auto count = uint32_t(std::min<size_t>(maxBytes, p.fifo.size() - p.fifoRead));
    if (dst && count) std::memcpy(dst, p.fifo.data() + p.fifoRead, count);
    p.fifoRead += count; p.transferState.localToHostPendingBytes = p.fifo.size() - p.fifoRead; return count;
}
bool GSVulkanBackend::ClearFramebuffer(const GSContext &c, uint32_t rgba)
{
    if (!c.frame.fbw || (c.frame.psm != GS_PSM_CT32 && c.frame.psm != GS_PSM_CT24 &&
        c.frame.psm != GS_PSM_CT16 && c.frame.psm != GS_PSM_CT16S)) return false;
    GSPrimitiveBatch b{}; b.state.context = c;
    b.state.context.test = 0; b.state.context.zbuf.zmask = true; b.state.prim.type = GS_PRIM_SPRITE;
    b.state.colclamp = 1; b.vertexCount = 2;
    b.vertices[0].x = float(c.scissor.x0) + c.xyoffset.ofx / 16.0f;
    b.vertices[0].y = float(c.scissor.y0) + c.xyoffset.ofy / 16.0f;
    b.vertices[1].x = float(c.scissor.x1 + 1u) + c.xyoffset.ofx / 16.0f;
    b.vertices[1].y = float(c.scissor.y1 + 1u) + c.xyoffset.ofy / 16.0f;
    for (auto &v : b.vertices) { v.r = uint8_t(rgba); v.g = uint8_t(rgba >> 8);
        v.b = uint8_t(rgba >> 16); v.a = uint8_t(rgba >> 24); }
    Submit(b); return true;
}
bool GSVulkanBackend::PresentInto(const GSPresentationRequest &request, PresentationFrame &out)
{
    ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::Present);   // DW5XL-DEBUG issue 109
    auto lock = [&] {   // DW5XL-DEBUG issue 128 step 0: the lock (and the native queue drawn first) timed apart
        ps2x::waittimes::PhaseScope lockScope(ps2x::waittimes::PresentLock);
        return m_impl->access(true, true);
    }();
    auto &p = *m_impl;
    p.applyOutput(p.currentScale.load(std::memory_order_relaxed));   // NEW RENDERER switched: paraLLEl-GS's samples
    p.saveCacheEarly();
    bool gpuScanout = false;
    bool updated = false;
    // The previous presentation's copied reads release their buffers here, under the device lock.
    p.scanoutState.recycleRetired();
    try
    {
        ps2x::waittimes::PhaseScope scanoutScope(ps2x::waittimes::PresentScanout);   // DW5XL-DEBUG issue 128 step 0
        presentVulkanGs(p.gs, p.device, p.scanoutState, request,
                        p.currentScale.load(std::memory_order_relaxed), p.dirty,
                        p.aaSamples.load(std::memory_order_relaxed) > Impl::minSamplesFor(p.currentScale.load(std::memory_order_relaxed)),
                        &p.pictureSource, &p.vramReader);
        p.dirty = false;
        gpuScanout = true;
        ++p.gpuPresentations;
    }
    catch (const std::exception &error)
    {
        // Preserve the fixed host viewport contract for display modes outside
        // the bounded GPU scanout bridge (native size). Rasterization remains Vulkan.
        std::fprintf(stderr, "[gs:vulkan] CPU display conversion: %s\n", error.what());
        ++ps2x::native::counters().shownCpu;   // issue 102 step 0
        p.syncNative(false, ps2x::native::Counters::WbCpuRead);   // the CPU conversion reads all of VRAM
        p.readSnapshot();
        out = p.scanout.PresentFromLocalMemory(request, &p.fieldWeaver);
        updated = static_cast<bool>(out);
        ++p.convertedPresentations;
        p.device.next_frame_context();
    }
    const char *stats = std::getenv("PS2X_STATS");
    if (stats && *stats && *stats != '0' && (p.gpuPresentations + p.convertedPresentations) % 300u == 0)
        std::fprintf(stderr, "[gs:vulkan] draws=%llu GPU scanouts=%llu CPU display conversions=%llu GPU pictures=%llu failed=%llu\n",
            static_cast<unsigned long long>(p.draws), static_cast<unsigned long long>(p.gpuPresentations),
            static_cast<unsigned long long>(p.convertedPresentations),
            static_cast<unsigned long long>(p.scanoutState.gpuPictures),
            static_cast<unsigned long long>(p.scanoutState.gpuPictureFailures));
    // Copy the completed readbacks without the device lock: the GS worker can keep drawing meanwhile.
    // Each read's slot buffer is only reused by a later presentation (this thread), after the copy.
    std::vector<VulkanGsScanoutState::StagedRead> reads = std::move(p.scanoutState.staged);
    p.scanoutState.staged.clear();
    lock.unlock();
    if (gpuScanout)
    {
        updated = finishVulkanGsPresentInto(p.device, p.scanoutState, reads, &p.fieldWeaver, out);
    }
    else if (!reads.empty())
    {
        PresentationFrame discarded;
        finishVulkanGsPresentInto(p.device, p.scanoutState, reads, &p.fieldWeaver, discarded);
    }
    lock.lock();
    p.scanoutState.retired = std::move(reads);
    return updated;
}
bool GSVulkanBackend::SetGpuPictureReceiver(std::function<bool(GpuSharedPicture &)> receiver, uint64_t windowDevice)
{
    // Issue 103 step 2: only when the window presents on this renderer's VkDevice (one device, VulkanShare)
    auto lock = m_impl->access(true, true); auto &p = *m_impl;
    const bool same = windowDevice != 0 && windowDevice == reinterpret_cast<uint64_t>(p.device.get_device());
    const bool usable = receiver && same;
    p.scanoutState.gpuReceiver = usable ? std::move(receiver) : std::function<bool(GpuSharedPicture &)>{};
    p.scanoutState.gpuHandoff = usable;
    if (receiver || windowDevice)
        std::fprintf(stderr, "[gs:vulkan] pictures to the window: %s\n",
                     usable ? "on the GPU (one Vulkan device)" : "from memory (the window has its own Vulkan device)");
    return usable;
}
std::shared_ptr<GSVulkanShare> GSVulkanBackend::VulkanShare()
{
    auto &p = *m_impl;
    if (!p.surfaces) return {};
    auto share = std::make_shared<GSVulkanShare>();
    share->context = p.contextHandle;
    share->queueLock = p.queueLock;
    share->surfaces = true;
    return share;
}
bool GSVulkanBackend::SubmitFieldScanout(const GSPresentationRequest &request)
{
    ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::Present);   // DW5XL-DEBUG issue 109
    // GS side, in order with the game's GS work (issue 023): reads the field the PS2 has just finished showing.
    auto lock = [&] {   // DW5XL-DEBUG issue 128 step 0: the lock (and the native queue drawn first) timed apart
        ps2x::waittimes::PhaseScope lockScope(ps2x::waittimes::PresentLock);
        return m_impl->access(true, true);
    }();
    auto &p = *m_impl;
    p.applyOutput(p.currentScale.load(std::memory_order_relaxed));   // NEW RENDERER switched: paraLLEl-GS's samples
    p.saveCacheEarly();
    try
    {
        ps2x::waittimes::PhaseScope scanoutScope(ps2x::waittimes::PresentScanout);   // DW5XL-DEBUG issue 128 step 0
        presentVulkanGs(p.gs, p.device, p.scanoutState, request,
                        p.currentScale.load(std::memory_order_relaxed), p.dirty,
                        p.aaSamples.load(std::memory_order_relaxed) > Impl::minSamplesFor(p.currentScale.load(std::memory_order_relaxed)),
                        &p.pictureSource, &p.vramReader);
    }
    catch (const std::exception &error)
    {
        // Display modes outside the GPU scanout bridge: the window reads them itself (PresentInto, CPU conversion,
        // which also reports other errors as before). Never thrown across the GS worker.
        static bool s_logged = false;
        if (!s_logged)
            std::fprintf(stderr, "[gs:vulkan] field scanout not supported, window reads instead: %s\n", error.what());
        s_logged = true;
        return false;
    }
    p.dirty = false;
    ++p.gpuPresentations;
    return true;
}
bool GSVulkanBackend::CollectFieldScanouts(PresentationFrame &out, uint64_t waitForField, uint64_t maxField)
{
    // Issue 103 A2: the reads were submitted with the fields (SubmitFieldScanout); collecting them reads no VRAM and
    // draws nothing: the native queue and its pictures stay as they are (before, every window frame wrote every newer
    // picture back, about 3 a game frame in battle, and split the native groups from the window thread)
    auto lock = m_impl->access(false); auto &p = *m_impl;
    p.scanoutState.recycleRetired();
    if (waitForField != UINT64_MAX)
    {
        // The window waits for the field it is about to show, without the device lock (the GS worker keeps drawing);
        // bounded by one PAL field like the field wait itself.
        Vulkan::Fence fence = pendingFieldReadFence(p.scanoutState, waitForField);
        if (fence)
        {
            p.scanoutState.windowWaitsOn = fence.get();   // issue 128 step 3: the GS worker does not ask it meanwhile
            lock.unlock();
            {
                ps2x::waittimes::Scope waitScope(ps2x::waittimes::MainFence);   // DW5XL-DEBUG issue 109
                fence->wait_timeout(20'000'000ull);
            }
            {
                ps2x::waittimes::Scope waitScope(ps2x::waittimes::GsLock);   // DW5XL-DEBUG issue 109
                lock.lock();
            }
            p.scanoutState.windowWaitsOn = nullptr;
            fence.reset();
        }
    }
    collectVulkanGsReads(p.device, p.scanoutState, maxField);
    // Copy without the device lock, as PresentInto does.
    std::vector<VulkanGsScanoutState::StagedRead> reads = std::move(p.scanoutState.staged);
    p.scanoutState.staged.clear();
    lock.unlock();
    const bool updated = finishVulkanGsPresentInto(p.device, p.scanoutState, reads, &p.fieldWeaver, out);
    lock.lock();
    p.scanoutState.retired = std::move(reads);
    return updated;
}
PresentationFrame GSVulkanBackend::Present(const GSPresentationRequest &request)
{
    ps2x::waittimes::PhaseScope phaseScope(ps2x::waittimes::Present);   // DW5XL-DEBUG issue 109
    auto &p = *m_impl;
    PresentInto(request, p.scanoutState.lastFrame);
    std::lock_guard<std::mutex> lock(p.scanoutState.frameMutex);
    return p.scanoutState.lastFrame;
}

void GSVulkanBackend::SetResolutionScale(uint32_t scale)
{
    auto lock = m_impl->access();
    m_impl->applyOutput(m_impl->supportedScale(scale));
}

uint32_t GSVulkanBackend::GetResolutionScale() const
{
    return m_impl->currentScale.load(std::memory_order_relaxed);
}

void GSVulkanBackend::SetAASamples(uint32_t samples)
{
    if (samples != 1 && samples != 2 && samples != 4 && samples != 8 && samples != 16) return;
    auto lock = m_impl->access();
    auto &p = *m_impl;
    p.requestedSamples = samples;
    p.applyOutput(p.currentScale.load(std::memory_order_relaxed));
}

uint32_t GSVulkanBackend::GetAASamples() const
{
    // Effective AA per output pixel (samples beyond what the output scale needs). With NEW RENDERER on: the choice,
    // kept for when it is switched off (paraLLEl-GS then runs without it).
    if (ps2x::native::Scene::drawNative()) return m_impl->requestedSamples;
    return std::max(1u, m_impl->aaSamples.load(std::memory_order_relaxed) /
                            Impl::minSamplesFor(m_impl->currentScale.load(std::memory_order_relaxed)));
}

// DW5XL (issue 027): save states. paraLLEl-GS keeps its own copy of VRAM and its register state; both go through
// its own interface (map_vram_read/map_vram_write, the register structs, clobber_register_state() after writing
// them back). Scanout buffers and the field weaver are rebuilt from the next fields, not saved.
void GSVulkanBackend::SerializeState(ps2x::StateArchive &a)
{
    auto lock = m_impl->access();
    auto &p = *m_impl;
    p.gs.flush();
    a.tag("GSVK");
    std::vector<uint8_t> vram(vramBytes);
    if (a.saving())
    {
        const void *mapped = p.gs.map_vram_read(0, vramBytes);
        if (!mapped)
            throw ps2x::StateError("Vulkan GS VRAM readback failed");
        std::memcpy(vram.data(), mapped, vramBytes);
    }
    a.raw(vram.data(), vramBytes);
    ParallelGS::RegisterState regs = p.gs.get_register_state();
    ParallelGS::PrivRegisterState priv = p.gs.get_priv_register_state();
    a.value(regs);
    a.value(priv);
    a.value(p.state);
    a.value(p.valid);
    a.value(p.transfer);
    a.value(p.transferState);
    a.value(p.uploadedBytes);
    a.vector(p.uploadTail);
    a.vector(p.fifo);
    uint64_t fifoRead = p.fifoRead;
    a.value(fifoRead);
    if (a.loading())
    {
        if (p.native) p.native->invalidatePages(std::bitset<512>().set());   // issue 101 M1: VRAM replaced
        void *mapped = p.gs.map_vram_write(0, vramBytes);
        if (!mapped)
            throw ps2x::StateError("Vulkan GS VRAM mapping failed");
        std::memcpy(mapped, vram.data(), vramBytes);
        p.gs.end_vram_write(0, vramBytes);
        p.gs.get_register_state() = regs;
        p.gs.get_priv_register_state() = priv;
        p.gs.clobber_register_state();
        std::memcpy(p.snapshot.data(), vram.data(), vramBytes);
        if (p.textures) p.textures->memory().reset(vram.data());   // DW5XL: the loaded memory is the known state
        p.fifoRead = size_t(fifoRead);
        p.scanoutState.reset();
        p.fieldWeaver.reset();
        p.dirty = true;
    }
}
