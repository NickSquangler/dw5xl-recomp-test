// Issue 135 step 7: see runtime/gs/gs_render_stream.h.
#include "runtime/gs/gs_render_stream.h"
#include "ThreadNaming.h"

#include <atomic>
#include <cfenv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <variant>
#include <vector>

namespace
{
struct CallSubmit { GSPrimitiveBatch batch; };
struct CallNative { GSNativeDraw draw; };
struct CallClut { GSTex0Reg tex0; GSTexClutReg clut; };
struct CallTransfer { GSTransferCommand command; };
struct CallUpload { std::vector<uint8_t> bytes; bool null = false; };
struct CallFlush {};
struct CallTextureFlush {};
struct CallSync { GSSyncReason reason; };
struct CallCamera { GSGameFrame camera; };
struct CallRecord { GSGameFrame frame; };
using Call = std::variant<CallNative, CallSubmit, CallClut, CallTransfer, CallUpload, CallFlush, CallTextureFlush, CallSync,
                          CallCamera, CallRecord>;
struct Queued { Call call; int round; };

// DW5XL-DEBUG: what made the caller wait for the render thread, counted (PS2X_STATS)
enum Reason { RPicture, RSync, RRead, RTransferRead, RSnapshot, RClear, ROther, RCount };
const char *const kReasonNames[RCount] = {"picture", "sync", "read", "transferRead", "transferStatus", "clear", "other"};
std::atomic<uint64_t> g_calls{0}, g_waits[RCount], g_waited[RCount], g_waitNs{0}, g_refused{0}, g_batches{0}, g_full{0};
std::atomic<bool> g_installed{false};

class RenderStreamBackend final : public GSRasterBackend
{
public:
    explicit RenderStreamBackend(std::unique_ptr<GSRasterBackend> inner) : m_inner(std::move(inner))
    {
        m_local.reserve(kChunk);
        g_installed.store(true);
        m_thread = std::thread([this] {
            ThreadNaming::SetCurrentThreadName("gs-render");
            renderLoop();
        });
    }
    ~RenderStreamBackend() override
    {
        {
            std::lock_guard<std::mutex> produce(m_produce);
            std::unique_lock<std::mutex> lock(m_mutex);
            publish(lock);
            m_idle.wait(lock, [this] { return m_fill.empty() && !m_busy; });
            m_quit = true;
        }
        m_work.notify_all();
        m_thread.join();
        m_inner.reset();
    }

    // In order with the draws: to the render thread
    void Submit(const GSPrimitiveBatch &batch) override { push(CallSubmit{batch}); }
    bool SubmitNative(const GSNativeDraw &draw) override
    {
        push(CallNative{draw});
        return true;   // refused on the render thread: its triangles are drawn there
    }
    void EndGameFrame(const GSGameFrame &frame) override { push(CallRecord{frame}); }
    void FrameCamera(const GSGameFrame &camera) override { push(CallCamera{camera}); }
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override { push(CallClut{tex0, texclut}); }
    void BeginTransfer(const GSTransferCommand &command) override
    {
        if (command.direction == 1u)   // a read-back: everything before it must be in VRAM
        {
            wait(RTransferRead, [&] { m_inner->BeginTransfer(command); });
            return;
        }
        push(CallTransfer{command});
    }
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override
    {
        CallUpload c;
        c.null = data == nullptr;
        if (data) c.bytes.assign(data, data + sizeBytes);
        push(std::move(c));
    }
    void Flush() override { push(CallFlush{}, true); }
    void TextureFlush() override { push(CallTextureFlush{}); }
    void Sync(GSSyncReason reason) override
    {
        if (reason == GSSyncReason::Finish) { push(CallSync{reason}, true); return; }
        wait(reason == GSSyncReason::Presentation ? RPicture : RSync, [&] { m_inner->Sync(reason); });
    }

    // Need an answer or a finished picture: after everything handed over
    void Initialize(uint8_t *vram, uint32_t vramSize) override { wait(ROther, [&] { m_inner->Initialize(vram, vramSize); }); }
    void Reset() override { wait(ROther, [&] { m_inner->Reset(); }); }
    void BeginCollectedFrame(const GSGameFrame &frame, const std::vector<const GSNativeDraw *> &meshes) override
    {
        wait(ROther, [&] { m_inner->BeginCollectedFrame(frame, meshes); });
    }
    void EndCollectedFrame() override { wait(ROther, [&] { m_inner->EndCollectedFrame(); }); }
    PresentationFrame Present(const GSPresentationRequest &request) override
    {
        PresentationFrame frame;
        wait(RPicture, [&] { frame = m_inner->Present(request); });
        return frame;
    }
    bool PresentInto(const GSPresentationRequest &request, PresentationFrame &out) override
    {
        bool updated = false;
        wait(RPicture, [&] { updated = m_inner->PresentInto(request, out); });
        return updated;
    }
    bool SubmitFieldScanout(const GSPresentationRequest &request) override
    {
        bool submitted = false;
        wait(RPicture, [&] { submitted = m_inner->SubmitFieldScanout(request); });
        return submitted;
    }
    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override
    {
        bool cleared = false;
        wait(RClear, [&] { cleared = m_inner->ClearFramebuffer(context, rgba); });
        return cleared;
    }
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override
    {
        uint32_t n = 0;
        wait(RRead, [&] { n = m_inner->ConsumeLocalToHostBytes(dst, maxBytes); });
        return n;
    }
    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override
    {
        uint32_t v = 0;
        self().wait(RRead, [&] { v = m_inner->ReadVram(psm, base, bw, x, y); });
        return v;
    }
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override
    {
        wait(RRead, [&] { m_inner->WriteVram(psm, base, bw, x, y, value); });
    }
    void SnapshotVram(std::vector<uint8_t> &out) const override { self().wait(RRead, [&] { m_inner->SnapshotVram(out); }); }
    GSTransferSnapshot GetTransferSnapshot() const override
    {
        GSTransferSnapshot snapshot;
        self().wait(RSnapshot, [&] { snapshot = m_inner->GetTransferSnapshot(); });
        return snapshot;
    }
    void SerializeState(ps2x::StateArchive &archive) override { wait(ROther, [&] { m_inner->SerializeState(archive); }); }
    void SetResolutionScale(uint32_t scale) override { wait(ROther, [&] { m_inner->SetResolutionScale(scale); }); }
    void SetAASamples(uint32_t samples) override { wait(ROther, [&] { m_inner->SetAASamples(samples); }); }

    // The window's own calls and plain getters: straight through (as without the stream)
    uint32_t GetResolutionScale() const override { return m_inner->GetResolutionScale(); }
    uint32_t GetAASamples() const override { return m_inner->GetAASamples(); }
    bool SetGpuPictureReceiver(std::function<bool(struct GpuSharedPicture &)> receiver, uint64_t windowDevice) override
    {
        return m_inner->SetGpuPictureReceiver(std::move(receiver), windowDevice);
    }
    std::shared_ptr<struct GSVulkanShare> VulkanShare() override { return m_inner->VulkanShare(); }
    bool CollectFieldScanouts(PresentationFrame &out, uint64_t waitForField, uint64_t maxField) override
    {
        return m_inner->CollectFieldScanouts(out, waitForField, maxField);
    }

private:
    // Calls are handed over in chunks: the caller fills one without the render thread's lock and hands it over when
    // it is full, at a Flush or Finish, and before anything that waits (2026-12-17: one hand-over per call cost about
    // 210 ms/s of both threads, out/135/s7.log: 600,000-840,000 calls and 13,000-16,000 sleeps a second).
    static constexpr size_t kChunk = 256;
    // Chunks waiting at most: a bound on memory when the render thread falls behind between two pictures (the caller
    // then waits for room), not a pacing knob.
    static constexpr size_t kMaxWaiting = 512;
    static constexpr size_t kSpare = 8;   // drawn chunks kept for the caller to empty and fill again

    RenderStreamBackend &self() const { return *const_cast<RenderStreamBackend *>(this); }

    void push(Call &&call, bool handOver = false)
    {
        const int round = std::fegetround();
        std::lock_guard<std::mutex> produce(m_produce);
        m_local.push_back({std::move(call), round});
        g_calls.fetch_add(1, std::memory_order_relaxed);
        if (m_local.size() < kChunk && !handOver) return;
        std::unique_lock<std::mutex> lock(m_mutex);
        publish(lock);
    }

    // The caller's chunk to the render thread (m_produce and m_mutex held; leaves m_mutex held).
    void publish(std::unique_lock<std::mutex> &lock)
    {
        if (m_local.empty()) return;
        if (m_fill.size() >= kMaxWaiting)
        {
            g_full.fetch_add(1, std::memory_order_relaxed);
            m_idle.wait(lock, [this] { return m_fill.size() < kMaxWaiting; });
        }
        m_fill.push_back(std::move(m_local));
        if (!m_spare.empty())
        {
            m_local = std::move(m_spare.back());
            m_spare.pop_back();
        }
        else
        {
            m_local = {};
            m_local.reserve(kChunk);
        }
        if (m_sleeping)
        {
            m_sleeping = false;
            m_work.notify_one();
        }
        if (!m_local.empty())   // a drawn chunk: emptied here, on the caller's thread, without the stream's lock
        {
            lock.unlock();
            m_local.clear();
            lock.lock();
        }
    }

    // Everything handed over is drawn, then `call` on the caller's thread. m_order keeps two callers apart and the
    // render thread out while it runs.
    template <class F> void wait(Reason reason, F &&call)
    {
        std::unique_lock<std::mutex> produce(m_produce);
        std::unique_lock<std::mutex> lock(m_mutex);
        publish(lock);
        produce.unlock();
        g_waits[reason].fetch_add(1, std::memory_order_relaxed);
        if (!m_fill.empty() || m_busy)
        {
            const auto from = std::chrono::steady_clock::now();
            m_idle.wait(lock, [this] { return m_fill.empty() && !m_busy; });
            g_waited[reason].fetch_add(1, std::memory_order_relaxed);
            g_waitNs.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - from).count()), std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> order(m_order);
        lock.unlock();
        call();
    }

    void renderLoop()
    {
        std::vector<std::vector<Queued>> run;
        std::unique_lock<std::mutex> lock(m_mutex);
        for (;;)
        {
            if (m_fill.empty())
            {
                if (m_quit) return;
                m_sleeping = true;
                m_work.wait(lock, [this] { return m_quit || !m_fill.empty(); });
                m_sleeping = false;
                continue;
            }
            run.swap(m_fill);
            m_busy = true;
            m_idle.notify_all();   // (room for a caller waiting at the bound)
            {
                std::lock_guard<std::mutex> order(m_order);
                lock.unlock();
                g_batches.fetch_add(1, std::memory_order_relaxed);
                const int saved = std::fegetround();
                int round = saved;
                for (std::vector<Queued> &chunk : run)
                {
                    m_inner->BeginCalls();   // (the backend's lock once per chunk, not per call)
                    for (Queued &q : chunk)
                    {
                        if (q.round != round) std::fesetround(round = q.round);
                        std::visit([this](auto &c) { run_(c); }, q.call);
                    }
                    m_inner->EndCalls();
                }
                if (round != saved) std::fesetround(saved);
            }
            lock.lock();
            // The drawn chunks go back as they are: the caller's thread empties one when it takes it (dropping the
            // meshes' references, which returns their batches to the pool, and freeing upload bytes there). Only a
            // few are kept so, so that batches do not stay out of the pool for long; the rest are emptied here.
            size_t kept = 0;
            for (std::vector<Queued> &chunk : run)
                if (m_spare.size() < kSpare) { m_spare.push_back(std::move(chunk)); ++kept; }
            if (kept < run.size())
            {
                lock.unlock();
                run.erase(run.begin(), run.begin() + std::ptrdiff_t(kept));
                run.clear();
                lock.lock();
            }
            run.clear();
            m_busy = false;
            if (m_fill.empty()) m_idle.notify_all();
        }
    }

    void run_(CallSubmit &c) { m_inner->Submit(c.batch); }
    void run_(CallNative &c)
    {
        if (m_inner->SubmitNative(c.draw)) return;
        g_refused.fetch_add(1, std::memory_order_relaxed);
        c.draw.expand();
        for (const GSPrimitiveBatch &batch : c.draw.triangles) m_inner->Submit(batch);
    }
    void run_(CallClut &c) { m_inner->LoadClut(c.tex0, c.clut); }
    void run_(CallTransfer &c) { m_inner->BeginTransfer(c.command); }
    void run_(CallUpload &c) { m_inner->UploadImage(c.null ? nullptr : c.bytes.data(), uint32_t(c.bytes.size())); }
    void run_(CallFlush &) { m_inner->Flush(); }
    void run_(CallTextureFlush &) { m_inner->TextureFlush(); }
    void run_(CallSync &c) { m_inner->Sync(c.reason); }
    void run_(CallCamera &c) { m_inner->FrameCamera(c.camera); }
    void run_(CallRecord &c) { m_inner->EndGameFrame(c.frame); }

    std::unique_ptr<GSRasterBackend> m_inner;
    std::mutex m_produce;             // the caller's chunk (taken before m_mutex)
    std::mutex m_mutex, m_order;
    std::condition_variable m_work;   // with m_mutex: calls for the render thread, quit
    std::condition_variable m_idle;   // with m_mutex: everything drawn, or room again
    std::vector<Queued> m_local;                 // the caller's chunk, not handed over yet (m_produce)
    std::vector<std::vector<Queued>> m_fill;     // handed over, not taken yet (m_mutex)
    std::vector<std::vector<Queued>> m_spare;    // emptied chunks to fill again (m_mutex)
    bool m_busy = false, m_sleeping = false, m_quit = false;
    std::thread m_thread;
};
} // namespace

bool renderStreamWanted()
{
    // On by default (owner 2026-12-17, issue 135 step 7); PS2X_RENDER_THREAD=0 turns it off.
    const char *v = std::getenv("PS2X_RENDER_THREAD");
    return !(v && v[0] == '0');
}

std::unique_ptr<GSRasterBackend> makeRenderStreamBackend(std::unique_ptr<GSRasterBackend> inner)
{
    return std::make_unique<RenderStreamBackend>(std::move(inner));
}

std::string renderStreamReport()
{
    if (!g_installed.load()) return {};
    static uint64_t lastCalls = 0, lastNs = 0, lastBatches = 0, lastWaits[RCount] = {}, lastWaited[RCount] = {};
    const uint64_t calls = g_calls.load(), ns = g_waitNs.load(), batches = g_batches.load();
    char buf[160];
    std::snprintf(buf, sizeof(buf), "calls=%llu taken in=%llu waitedMs=%.1f |", static_cast<unsigned long long>(calls - lastCalls),
                  static_cast<unsigned long long>(batches - lastBatches), double(ns - lastNs) / 1e6);
    std::string out = buf;
    lastCalls = calls; lastNs = ns; lastBatches = batches;
    for (int r = 0; r < RCount; ++r)
    {
        const uint64_t w = g_waits[r].load(), d = g_waited[r].load();
        std::snprintf(buf, sizeof(buf), " %s=%llu/%llu", kReasonNames[r], static_cast<unsigned long long>(d - lastWaited[r]),
                      static_cast<unsigned long long>(w - lastWaits[r]));
        out += buf;
        lastWaits[r] = w; lastWaited[r] = d;
    }
    std::snprintf(buf, sizeof(buf), " (waited/asked) | refused total=%llu full total=%llu", static_cast<unsigned long long>(g_refused.load()),
                  static_cast<unsigned long long>(g_full.load()));
    return out + buf;
}
