// Issue 103 step 1: see runtime/gs/gs_frame_queue.h.
#include "runtime/gs/gs_frame_queue.h"
#include "runtime/native/native_scene.h"

#include <algorithm>
#include <bitset>
#include <cfenv>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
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
using Call = std::variant<CallSubmit, CallNative, CallClut, CallTransfer, CallUpload, CallFlush, CallTextureFlush, CallSync>;
struct Queued { Call call; int round; };

class FrameQueueBackend final : public GSRasterBackend
{
public:
    explicit FrameQueueBackend(std::unique_ptr<GSRasterBackend> inner) : m_inner(std::move(inner)) {}
    ~FrameQueueBackend() override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        split(lock, [] {});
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
        std::vector<Queued> calls;
        calls.swap(m_queue);
        m_writes.reset();
        std::unique_lock<std::mutex> order(m_order);
        lock.unlock();
        ++ps2x::native::counters().framesCollected;
        // the record first: the renderer knows the frame's camera before its draws
        m_inner->EndGameFrame(frame);
        std::vector<const GSNativeDraw *> meshes;
        for (const Queued &q : calls)
            if (const auto *n = std::get_if<CallNative>(&q.call)) meshes.push_back(&n->draw);
        m_inner->BeginCollectedFrame(frame, meshes);
        replay(calls);
        m_inner->EndCollectedFrame();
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
            ++ps2x::native::counters().splitByRead;
            split(lock, [&] { m_inner->BeginTransfer(command); });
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
            // before a picture is shown (PresentInto follows): only the displayed pages must be complete, which
            // the presentation itself checks; the inner sync works on what it has
            forward(lock, [&] { m_inner->Sync(reason); });
            return;
        }
        if (m_collecting && !m_queue.empty()) ++(reason == GSSyncReason::Reset ? ps2x::native::counters().splitOther
                                                                                  : ps2x::native::counters().splitByRead);
        if (reason == GSSyncReason::Reset) stopCollecting();
        split(lock, [&] { m_inner->Sync(reason); });
    }

    PresentationFrame Present(const GSPresentationRequest &request) override
    {
        PresentationFrame frame;
        present(request, [&] { frame = m_inner->Present(request); });
        return frame;
    }

    bool PresentInto(const GSPresentationRequest &request, PresentationFrame &out) override
    {
        bool updated = false;
        present(request, [&] { updated = m_inner->PresentInto(request, out); });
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
        present(request, [&] { submitted = m_inner->SubmitFieldScanout(request); });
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
        split(lock, [&] { cleared = m_inner->ClearFramebuffer(context, rgba); });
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

    // The inner backend sees every call in the order the GS front end made them: each call to it holds m_order,
    // taken while m_mutex is held, so a replay of earlier work (another thread) finishes first.
    template <class F> void forward(std::unique_lock<std::mutex> &lock, F &&call)
    {
        std::unique_lock<std::mutex> order(m_order);
        lock.unlock();
        call();
    }

    // The queue drawn (not as a whole game frame), then `call` (if any).
    template <class F> void split(std::unique_lock<std::mutex> &lock, F &&call)
    {
        std::vector<Queued> calls;
        calls.swap(m_queue);
        m_writes.reset();
        std::unique_lock<std::mutex> order(m_order);
        lock.unlock();
        replay(calls);
        call();
    }

    template <class F> void read(F &&call)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting && !m_queue.empty()) ++ps2x::native::counters().splitByRead;
        split(lock, call);
    }

    template <class F> void direct(bool stop, F &&call)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_collecting && !m_queue.empty()) ++ps2x::native::counters().splitOther;
        if (stop) stopCollecting();
        split(lock, call);
    }

    // A picture shown: when it reads pages the queued work writes, the work is drawn first (a split); when several
    // fields pass without a record, collecting stops (another screen). Otherwise the picture is shown at once and
    // the frame stays collected.
    template <class F> void present(const GSPresentationRequest &request, F &&call)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_lastTick = std::max(m_lastTick, request.vsyncTick);
        if (m_collecting && request.vsyncTick > m_recordTick + kFieldsWithoutRecord)
        {
            ++ps2x::native::counters().collectStops;
            stopCollecting();
            split(lock, call);
            return;
        }
        const std::bitset<512> shown = m_collecting && !m_queue.empty() ? displayPages(request) : std::bitset<512>{};
        if ((shown & m_writes).any())
        {
            // only the held calls up to the last one that writes the shown pages are drawn first (DW5: the copy of
            // the finished picture into the shown buffer, sent after the frame record); the rest stays held
            size_t last = 0;
            for (size_t i = 0; i < m_queue.size(); ++i)
                if ((writes(m_queue[i].call) & shown).any()) last = i + 1;
            std::vector<Queued> head(std::make_move_iterator(m_queue.begin()),
                                     std::make_move_iterator(m_queue.begin() + std::ptrdiff_t(last)));
            m_queue.erase(m_queue.begin(), m_queue.begin() + std::ptrdiff_t(last));
            m_writes.reset();
            for (const Queued &q : m_queue) m_writes |= writes(q.call);
            if (std::any_of(head.begin(), head.end(), [](const Queued &q) { return std::holds_alternative<CallNative>(q.call); }))
                ++ps2x::native::counters().splitByDisplay;   // a frame's own batches drawn early: a real split
            std::unique_lock<std::mutex> order(m_order);
            lock.unlock();
            replay(head);
            call();
            return;
        }
        forward(lock, call);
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

    void replay(const std::vector<Queued> &calls)
    {
        const int saved = std::fegetround();
        for (const Queued &q : calls)
        {
            std::fesetround(q.round);
            std::visit([this](const auto &c) { run(c); }, q.call);
        }
        std::fesetround(saved);
    }
    void run(const CallSubmit &c) { m_inner->Submit(c.batch); }
    void run(const CallNative &c)
    {
        if (!m_inner->SubmitNative(c.draw))
            for (const GSPrimitiveBatch &batch : c.draw.triangles)
                m_inner->Submit(batch);
    }
    void run(const CallClut &c) { m_inner->LoadClut(c.tex0, c.clut); }
    void run(const CallTransfer &c) { m_inner->BeginTransfer(c.command); }
    void run(const CallUpload &c) { m_inner->UploadImage(c.bytes.empty() ? nullptr : c.bytes.data(), uint32_t(c.bytes.size())); }
    void run(const CallFlush &) { m_inner->Flush(); }
    void run(const CallTextureFlush &) { m_inner->TextureFlush(); }
    void run(const CallSync &c) { m_inner->Sync(c.reason); }

    static constexpr uint64_t kFieldsWithoutRecord = 4;
    std::unique_ptr<GSRasterBackend> m_inner;
    std::mutex m_mutex, m_order;
    std::vector<Queued> m_queue;
    std::bitset<512> m_writes;
    bool m_collecting = false;
    uint64_t m_lastTick = 0, m_recordTick = 0;
};
} // namespace

bool frameQueueWanted()
{
    // Off by default since 2026-12-15 (owner): holding a battle frame until its record made the window show every
    // other frame (owner's A/B: 27.9 pictures a second shown twice with it, 4.2 without; worst frame p95 90 vs 37 ms).
    // PS2X_FRAME_QUEUE=1 turns it on until that is fixed.
    const char *v = std::getenv("PS2X_FRAME_QUEUE");
    return v && v[0] == '1';
}

std::unique_ptr<GSRasterBackend> makeFrameQueueBackend(std::unique_ptr<GSRasterBackend> inner)
{
    return std::make_unique<FrameQueueBackend>(std::move(inner));
}
