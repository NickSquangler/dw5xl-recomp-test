// Issue 103 step 1: see runtime/gs/gs_frame_queue.h.
#include "runtime/gs/gs_frame_queue.h"
#include "runtime/native/native_scene.h"

#include <algorithm>
#include <atomic>
#include <bitset>
#include <cfenv>
#include <condition_variable>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <thread>
#include <variant>
#include <vector>

namespace
{
// The VRAM pages (8 KB each, 512 of them) a rectangle of a buffer covers (as gs_native_renderer.cpp's markPages):
// base in blocks (256 bytes), width in 64-pixel units; conservative.
void markPages(std::bitset<512> &pages, uint32_t base, uint32_t bw, uint32_t psm, uint32_t x0, uint32_t y0, uint32_t w,
               uint32_t h)
{
    uint32_t pw = 64, ph = 32;
    switch (psm & 0x3Fu)
    {
    case 0x02: case 0x0A: case 0x32: case 0x3A: ph = 64; break;
    case 0x13: pw = 128; ph = 64; break;
    case 0x14: pw = 128; ph = 128; break;
    default: break;
    }
    if (!w || !h) return;
    const uint32_t stride = std::max<uint32_t>(bw * 64u / pw, 1u);
    const uint32_t first = base / 32u, spill = (base % 32u) ? 1u : 0u;
    const uint32_t px0 = x0 / pw, px1 = std::min((x0 + w - 1u) / pw, stride - 1u), py0 = y0 / ph, py1 = (y0 + h - 1u) / ph;
    if (py1 - py0 >= 512u || px0 > px1) { pages.set(); return; }
    for (uint32_t py = py0; py <= py1; ++py)
        for (uint32_t px = px0; px <= px1; ++px)
            for (uint32_t k = 0; k <= spill; ++k)
                pages.set((first + py * stride + px + k) & 511u);
}

void markDraw(std::bitset<512> &pages, const GSContext &c)
{
    const uint32_t x0 = c.scissor.x0, y0 = c.scissor.y0;
    const uint32_t x1 = std::max<uint32_t>(c.scissor.x1, x0), y1 = std::max<uint32_t>(c.scissor.y1, y0);
    markPages(pages, c.frame.fbp * 32u, std::max<uint32_t>(c.frame.fbw, 1u), c.frame.psm, x0, y0, x1 - x0 + 1u, y1 - y0 + 1u);
}

// The pages a presentation reads: the enabled circuits' buffers (DISPFB, DISPLAY) as the scanout decodes them
// (gs_vulkan_scanout.cpp decodeCircuit: interlaced frame mode reads half the display's lines per field), with the
// DBX/DBY offset.
std::bitset<512> displayPages(const GSPresentationRequest &r)
{
    std::bitset<512> pages;
    const bool frameFields = (r.smode2 & 3u) == 3u;
    const uint64_t fb[2] = {r.dispfb1, r.dispfb2}, disp[2] = {r.display1, r.display2};
    for (int i = 0; i < 2; ++i)
    {
        if (!((r.pmode >> i) & 1u)) continue;
        const uint32_t fbp = uint32_t(fb[i] & 0x1FFu), fbw = uint32_t((fb[i] >> 9) & 0x3Fu), psm = uint32_t((fb[i] >> 15) & 0x1Fu);
        const uint32_t dbx = uint32_t((fb[i] >> 32) & 0x7FFu), dby = uint32_t((fb[i] >> 43) & 0x7FFu);
        const uint32_t magh = uint32_t((disp[i] >> 23) & 0xFu), magv = uint32_t((disp[i] >> 27) & 0x3u);
        const uint32_t dw = uint32_t((disp[i] >> 32) & 0xFFFu), dh = uint32_t((disp[i] >> 44) & 0x7FFu);
        if (!fbw) continue;
        uint32_t lines = (dh + 1u) / (magv + 1u);
        if (frameFields) lines = (lines + 1u) / 2u;
        const uint32_t width = (dw + 1u) / (magh + 1u) + dbx, height = lines + dby;
        markPages(pages, fbp * 32u, fbw, psm, 0u, 0u, std::min(width, fbw * 64u), height);
    }
    return pages;
}

struct CallSubmit { GSPrimitiveBatch batch; };
struct CallNative { GSNativeDraw draw; };
struct CallClut { GSTex0Reg tex0; GSTexClutReg clut; };
struct CallTransfer { GSTransferCommand command; };
struct CallUpload { std::vector<uint8_t> bytes; };
struct CallFlush {};
struct CallTextureFlush {};
struct CallSync { GSSyncReason reason; };
struct CallCamera { GSGameFrame camera; };   // issue 123 step 1
using Call = std::variant<CallSubmit, CallNative, CallClut, CallTransfer, CallUpload, CallFlush, CallTextureFlush, CallSync,
                          CallCamera>;
struct Queued { Call call; int round; };

// Held calls handed to the renderer: a whole game frame (with its record) or, when something needs results now, the
// calls held so far. `first` numbers its first call in the order of all handed-over calls.
struct Work
{
    bool frame = false;
    GSGameFrame record{};
    std::vector<Queued> calls;
    std::bitset<512> writes;
    uint64_t first = 0;
};

// Issue 103 Addendum A1 option 1 (RT64-style): while a battle frame is collected, the pictures (Present, PresentInto,
// SubmitFieldScanout, Sync(Presentation)) go to the renderer at once and show what it has drawn: the last finished
// picture. Only draws and what must stay in order with them wait for the frame record; then the frame goes whole to the
// queue's render thread (one frame drawn while the next is collected), so the GS worker never draws a frame in one
// burst. A picture waits only for a handed-over frame's writes to the pages it shows (never shown half drawn).
class FrameQueueBackend final : public GSRasterBackend
{
public:
    FrameQueueBackend(std::unique_ptr<GSRasterBackend> inner, bool renderThread)
        : m_inner(std::move(inner)), m_threaded(renderThread) {}
    ~FrameQueueBackend() override
    {
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            drain(lock, [] {});
        }
        if (m_thread.joinable())
        {
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_quit = true;
            }
            m_cv.notify_all();
            m_thread.join();
        }
    }

    void Initialize(uint8_t *vram, uint32_t vramSize) override { direct(true, [&] { m_inner->Initialize(vram, vramSize); }); }
    void Reset() override { direct(true, [&] { m_inner->Reset(); }); }

    void Submit(const GSPrimitiveBatch &batch) override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting)
        {
            markDraw(m_writes, batch.state.context);
            push(CallSubmit{batch});
            return;
        }
        forward(lock, [&] { m_inner->Submit(batch); });
    }

    bool SubmitNative(const GSNativeDraw &draw) override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting)
        {
            if (draw.compact)   // issue 135: a held frame keeps whole triangles (its users read them)
            {
                GSNativeDraw whole = draw;
                whole.expand();
                for (const GSPrimitiveBatch &b : whole.triangles) markDraw(m_writes, b.state.context);
                push(CallNative{std::move(whole)});
                return true;
            }
            for (const GSPrimitiveBatch &b : draw.triangles) markDraw(m_writes, b.state.context);
            push(CallNative{draw});
            return true;   // refused at replay: its triangles are drawn then, as the GS front end would
        }
        bool accepted = false;
        forward(lock, [&] { accepted = m_inner->SubmitNative(draw); });
        return accepted;
    }

    void EndGameFrame(const GSGameFrame &frame) override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (!m_collecting)
        {
            // the first record (or the first after a stop): forward it, collect from the next call on
            m_collecting = true;
            m_recordTick = m_lastTick;
            forward(lock, [&] { m_inner->EndGameFrame(frame); });
            return;
        }
        m_recordTick = m_lastTick;
        Work work;
        work.frame = true;
        work.record = frame;
        work.calls.swap(m_queue);
        work.writes = m_writes;
        m_writes.reset();
        ++ps2x::native::counters().framesCollected;
        if (!m_threaded)
        {
            work.first = m_handedOff;
            m_handedOff += work.calls.size();
            std::unique_lock<std::mutex> order(m_order);
            lock.unlock();
            runWork(work, false);
            return;
        }
        // one frame drawn while the next is collected: the previous one must be finished first
        if (!m_pending.empty())
        {
            ++ps2x::native::counters().recordWaits;
            m_cv.wait(lock, [this] { return m_pending.empty(); });
        }
        handOff(std::move(work));
    }

    void FrameCamera(const GSGameFrame &camera) override   // issue 123 step 1: in order with the frame's calls
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting) { push(CallCamera{camera}); return; }
        forward(lock, [&] { m_inner->FrameCamera(camera); });
    }

    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting) { push(CallClut{tex0, texclut}); return; }
        forward(lock, [&] { m_inner->LoadClut(tex0, texclut); });
    }

    void BeginTransfer(const GSTransferCommand &command) override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (command.direction == 1u)   // a read-back: the frame's work so far must be in VRAM first
        {
            if (m_collecting && !m_queue.empty()) ++ps2x::native::counters().splitByRead;
            drain(lock, [&] { m_inner->BeginTransfer(command); });
            return;
        }
        if (m_collecting)
        {
            const auto &b = command.bitbltbuf;
            markPages(m_writes, b.dbp, std::max<uint32_t>(b.dbw, 1u), b.dpsm, command.trxpos.dsax, command.trxpos.dsay,
                      command.trxreg.rrw, command.trxreg.rrh);
            push(CallTransfer{command});
            return;
        }
        forward(lock, [&] { m_inner->BeginTransfer(command); });
    }

    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting)
        {
            push(CallUpload{data ? std::vector<uint8_t>(data, data + sizeBytes) : std::vector<uint8_t>{}});
            return;
        }
        forward(lock, [&] { m_inner->UploadImage(data, sizeBytes); });
    }

    void Flush() override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting) { push(CallFlush{}); return; }
        forward(lock, [&] { m_inner->Flush(); });
    }

    void TextureFlush() override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting) { push(CallTextureFlush{}); return; }
        forward(lock, [&] { m_inner->TextureFlush(); });
    }

    void Sync(GSSyncReason reason) override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (reason == GSSyncReason::Finish && m_collecting) { push(CallSync{reason}); return; }
        if (reason == GSSyncReason::Presentation)
        {
            // before a picture is shown (PresentInto follows): a display call, it waits for nothing held
            display(lock, [&] { m_inner->Sync(reason); });
            return;
        }
        if (m_collecting && !m_queue.empty()) ++(reason == GSSyncReason::Reset ? ps2x::native::counters().splitOther
                                                                                  : ps2x::native::counters().splitByRead);
        if (reason == GSSyncReason::Reset) stopCollecting();
        drain(lock, [&] { m_inner->Sync(reason); });
    }

    PresentationFrame Present(const GSPresentationRequest &request) override
    {
        PresentationFrame frame;
        present(request, [&](const GSPresentationRequest &r) { frame = m_inner->Present(r); });
        return frame;
    }

    bool PresentInto(const GSPresentationRequest &request, PresentationFrame &out) override
    {
        bool updated = false;
        present(request, [&](const GSPresentationRequest &r) { updated = m_inner->PresentInto(r, out); });
        return updated;
    }

    bool SetGpuPictureReceiver(std::function<bool(struct GpuSharedPicture &)> receiver, uint64_t windowDevice) override
    {
        return m_inner->SetGpuPictureReceiver(std::move(receiver), windowDevice);
    }

    // issue 103 step 2: the renderer's device for the window (one Vulkan device), through the queue
    std::shared_ptr<struct GSVulkanShare> VulkanShare() override { return m_inner->VulkanShare(); }

    bool SubmitFieldScanout(const GSPresentationRequest &request) override
    {
        bool submitted = false;
        present(request, [&](const GSPresentationRequest &r) { submitted = m_inner->SubmitFieldScanout(r); });
        return submitted;
    }

    bool CollectFieldScanouts(PresentationFrame &out, uint64_t waitForField, uint64_t maxField) override
    {
        return m_inner->CollectFieldScanouts(out, waitForField, maxField);   // reads already submitted, window thread
    }

    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override
    {
        bool cleared = false;
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting && !m_queue.empty()) ++ps2x::native::counters().splitOther;
        drain(lock, [&] { cleared = m_inner->ClearFramebuffer(context, rgba); });
        return cleared;
    }

    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override
    {
        uint32_t n = 0;
        read([&] { n = m_inner->ConsumeLocalToHostBytes(dst, maxBytes); });
        return n;
    }

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override
    {
        uint32_t v = 0;
        const_cast<FrameQueueBackend *>(this)->read([&] { v = m_inner->ReadVram(psm, base, bw, x, y); });
        return v;
    }

    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override
    {
        read([&] { m_inner->WriteVram(psm, base, bw, x, y, value); });
    }

    void SnapshotVram(std::vector<uint8_t> &out) const override
    {
        const_cast<FrameQueueBackend *>(this)->read([&] { m_inner->SnapshotVram(out); });
    }

    GSTransferSnapshot GetTransferSnapshot() const override
    {
        GSTransferSnapshot snapshot;
        const_cast<FrameQueueBackend *>(this)->read([&] { snapshot = m_inner->GetTransferSnapshot(); });
        return snapshot;
    }

    void SerializeState(ps2x::StateArchive &archive) override { direct(true, [&] { m_inner->SerializeState(archive); }); }
    void SetResolutionScale(uint32_t scale) override { direct(false, [&] { m_inner->SetResolutionScale(scale); }); }
    uint32_t GetResolutionScale() const override { return m_inner->GetResolutionScale(); }
    void SetAASamples(uint32_t samples) override { direct(false, [&] { m_inner->SetAASamples(samples); }); }
    uint32_t GetAASamples() const override { return m_inner->GetAASamples(); }

private:
    void push(Call call)
    {
        m_queue.push_back({std::move(call), std::fegetround()});
        ++ps2x::native::counters().collectedCalls;
    }

    // Every call the inner backend gets holds m_order. Calls in stream order (draws when not collecting, reads, the
    // held work) first wait until everything handed over is drawn; m_order is taken while m_mutex is held, so a call
    // made later on another thread comes later.
    void waitDrawn(std::unique_lock<std::mutex> &lock, uint64_t upTo)
    {
        if (!m_threaded || m_done.load() >= upTo) return;   // inline: drawn by whoever holds m_order
        ++m_waiters;
        m_cv.wait(lock, [&] { return m_done.load() >= upTo; });
        --m_waiters;
    }

    template <class F> void forward(std::unique_lock<std::mutex> &lock, F &&call)
    {
        waitDrawn(lock, m_handedOff);
        std::unique_lock<std::mutex> order(m_order);
        lock.unlock();
        call();
    }

    // What needs results now: the held calls drawn (not as a whole game frame), then `call`.
    template <class F> void drain(std::unique_lock<std::mutex> &lock, F &&call)
    {
        Work work;
        work.calls.swap(m_queue);
        work.writes = m_writes;
        m_writes.reset();
        if (!m_threaded)
        {
            work.first = m_handedOff;
            m_handedOff += work.calls.size();
            std::unique_lock<std::mutex> order(m_order);
            lock.unlock();
            runWork(work, false);
            call();
            return;
        }
        if (!work.calls.empty()) handOff(std::move(work));
        forward(lock, call);
    }

    template <class F> void read(F &&call)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting && !m_queue.empty()) ++ps2x::native::counters().splitByRead;
        drain(lock, call);
    }

    template <class F> void direct(bool stop, F &&call)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting && !m_queue.empty()) ++ps2x::native::counters().splitOther;
        if (stop) stopCollecting();
        drain(lock, call);
    }

    // A display call: to the renderer at once, between two of the render thread's calls (it gives way).
    template <class F> void display(std::unique_lock<std::mutex> &lock, F &&call)
    {
        ++m_displayWaiting;
        lock.unlock();
        {
            std::lock_guard<std::mutex> order(m_order);
            call();
        }
        --m_displayWaiting;
        std::lock_guard<std::mutex> relock(m_mutex);
        m_cv.notify_all();
    }

    // A picture: shown at once from what the renderer has drawn. When several fields pass without a record (another
    // screen), collecting stops and the held calls are drawn first. While held calls write the shown pages, the window
    // keeps the last finished picture: the field it was drawn for is the front end's stamp as of the last record. It
    // waits only for frames already handed to the render thread that write the shown pages.
    template <class F> void present(const GSPresentationRequest &request, F &&call)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_lastTick = std::max(m_lastTick, request.vsyncTick);
        if (m_collecting && request.vsyncTick > m_recordTick + kFieldsWithoutRecord)
        {
            ++ps2x::native::counters().collectStops;
            stopCollecting();
            drain(lock, [&] { call(request); });
            return;
        }
        GSPresentationRequest shownRequest = request;
        if (m_collecting && (!m_queue.empty() || !m_pending.empty()))
        {
            const std::bitset<512> shown = displayPages(request);
            if ((shown & m_writes).any())
            {
                ++ps2x::native::counters().picturesAhead;
                shownRequest.fieldTarget = request.fieldTargetAtRecord;
            }
            uint64_t upTo = 0;
            for (const Work &work : m_pending)
            {
                if (!(work.writes & shown).any()) continue;
                for (size_t i = work.calls.size(); i-- > 0;)
                    if ((writes(work.calls[i].call) & shown).any()) { upTo = std::max<uint64_t>(upTo, work.first + i + 1u); break; }
            }
            if (m_done.load() < upTo)
            {
                ++ps2x::native::counters().pictureWaits;
                waitDrawn(lock, upTo);
            }
        }
        display(lock, [&] { call(shownRequest); });
    }

    static std::bitset<512> writes(const Call &call)
    {
        std::bitset<512> pages;
        if (const auto *c = std::get_if<CallSubmit>(&call)) markDraw(pages, c->batch.state.context);
        else if (const auto *n = std::get_if<CallNative>(&call))
        {
            for (const GSPrimitiveBatch &b : n->draw.triangles) markDraw(pages, b.state.context);
        }
        else if (const auto *t = std::get_if<CallTransfer>(&call))
        {
            const auto &b = t->command.bitbltbuf;
            markPages(pages, b.dbp, std::max<uint32_t>(b.dbw, 1u), b.dpsm, t->command.trxpos.dsax, t->command.trxpos.dsay,
                      t->command.trxreg.rrw, t->command.trxreg.rrh);
        }
        return pages;
    }

    void stopCollecting() { m_collecting = false; }

    // To the render thread (m_mutex held); started on first use.
    void handOff(Work &&work)
    {
        work.first = m_handedOff;
        m_handedOff += work.calls.size() + 1u;   // + 1: the work's end (EndCollectedFrame), so a wait covers it
        m_pending.push_back(std::move(work));
        if (!m_thread.joinable()) m_thread = std::thread([this] { renderLoop(); });
        m_cv.notify_all();
    }

    void renderLoop()
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        for (;;)
        {
            m_cv.wait(lock, [this] { return m_quit || !m_pending.empty(); });
            if (m_pending.empty()) return;
            Work &work = m_pending.front();   // stays (a deque keeps references) until drawn: pictures look at it
            lock.unlock();
            runWork(work, true);
            lock.lock();
            m_pending.pop_front();
            m_cv.notify_all();
        }
    }

    // Draws one work item. On the render thread (`threaded`) each call takes m_order on its own and gives way to a
    // waiting display call; m_done counts the calls drawn (and the end). Inline, m_order is already held.
    void runWork(const Work &work, bool threaded)
    {
        const auto step = [&](auto &&f) {
            if (threaded)
            {
                if (m_displayWaiting.load())
                {
                    std::unique_lock<std::mutex> lock(m_mutex);
                    m_cv.wait(lock, [this] { return m_displayWaiting.load() == 0; });
                }
                std::lock_guard<std::mutex> order(m_order);
                f();
            }
            else
                f();
        };
        const auto drawn = [&] {
            ++m_done;
            if (threaded && m_waiters.load())
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_cv.notify_all();
            }
        };
        std::vector<const GSNativeDraw *> meshes;
        if (work.frame)
        {
            for (const Queued &q : work.calls)
                if (const auto *n = std::get_if<CallNative>(&q.call)) meshes.push_back(&n->draw);
            // the record first: the renderer knows the frame's camera before its draws
            step([&] {
                m_inner->EndGameFrame(work.record);
                m_inner->BeginCollectedFrame(work.record, meshes);
            });
        }
        const int saved = std::fegetround();
        for (const Queued &q : work.calls)
        {
            step([&] {
                std::fesetround(q.round);
                std::visit([this](const auto &c) { run(c); }, q.call);
            });
            drawn();
        }
        std::fesetround(saved);
        if (work.frame) step([&] { m_inner->EndCollectedFrame(); });
        if (threaded) drawn();   // the end (handOff counted it)
    }
    void run(const CallSubmit &c) { m_inner->Submit(c.batch); }
    void run(const CallNative &c)
    {
        if (!m_inner->SubmitNative(c.draw))
            for (const GSPrimitiveBatch &batch : c.draw.triangles)
                m_inner->Submit(batch);
    }
    void run(const CallClut &c) { m_inner->LoadClut(c.tex0, c.clut); }
    void run(const CallCamera &c) { m_inner->FrameCamera(c.camera); }
    void run(const CallTransfer &c) { m_inner->BeginTransfer(c.command); }
    void run(const CallUpload &c) { m_inner->UploadImage(c.bytes.empty() ? nullptr : c.bytes.data(), uint32_t(c.bytes.size())); }
    void run(const CallFlush &) { m_inner->Flush(); }
    void run(const CallTextureFlush &) { m_inner->TextureFlush(); }
    void run(const CallSync &c) { m_inner->Sync(c.reason); }

    static constexpr uint64_t kFieldsWithoutRecord = 4;
    std::unique_ptr<GSRasterBackend> m_inner;
    const bool m_threaded;
    std::mutex m_mutex, m_order;
    std::condition_variable m_cv;   // with m_mutex: work handed over or drawn, display calls done, quit
    std::vector<Queued> m_queue;    // the frame being collected
    std::bitset<512> m_writes;      // the pages it writes
    std::deque<Work> m_pending;     // handed to the render thread, not yet drawn (the front one being drawn)
    uint64_t m_handedOff = 0;       // calls handed over so far (with each work's end)
    std::atomic<uint64_t> m_done{0};
    std::atomic<int> m_waiters{0}, m_displayWaiting{0};
    std::thread m_thread;
    bool m_quit = false;
    bool m_collecting = false;
    uint64_t m_lastTick = 0, m_recordTick = 0;
};
} // namespace

bool frameQueueWanted()
{
    // Off by default since 2026-12-15 (owner): holding a battle frame until its record made the window show every
    // other frame (owner's A/B: 27.9 pictures a second shown twice with it, 4.2 without; worst frame p95 90 vs 37 ms).
    // Issue 103 A1 (second try, RT64-style: pictures pass, the frame is drawn on a render thread) stays off until the
    // owner's timing; PS2X_FRAME_QUEUE=1 turns it on.
    const char *v = std::getenv("PS2X_FRAME_QUEUE");
    return v && v[0] == '1';
}

bool frameQueueThreadWanted()
{
    // PS2X_FRAME_QUEUE_THREAD=0: held frames drawn on the thread that sends the record (as before A1), for comparisons
    const char *v = std::getenv("PS2X_FRAME_QUEUE_THREAD");
    return !(v && v[0] == '0');
}

std::unique_ptr<GSRasterBackend> makeFrameQueueBackend(std::unique_ptr<GSRasterBackend> inner, bool renderThread)
{
    return std::make_unique<FrameQueueBackend>(std::move(inner), renderThread);
}
