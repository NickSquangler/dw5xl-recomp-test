// Issue 135 step 7: the render stream (runtime/gs/gs_render_stream.h) hands the inner backend the same calls in the
// same order with the same bytes as a direct caller would, a read sees everything before it, a refused native draw
// arrives as its triangles, and shutting down with calls waiting loses none. No game data.
#include "runtime/gs/gs_render_stream.h"
#include "runtime/native/native_scene.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace
{
int g_fail = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_fail; } } while (0)

uint64_t hashBytes(const void *p, size_t n, uint64_t h = 1469598103934665603ull)
{
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

struct Entry { char kind; uint64_t hash; bool operator==(const Entry &o) const { return kind == o.kind && hash == o.hash; } };

// Records what it is given. Slow now and then, so the caller runs ahead of it.
class Recorder final : public GSRasterBackend
{
public:
    explicit Recorder(bool slow) : m_slow(slow) {}
    std::vector<Entry> log;
    void note(char kind, uint64_t hash)
    {
        if (m_slow && (log.size() % 997u) == 0u) std::this_thread::sleep_for(std::chrono::microseconds(300));
        log.push_back({kind, hash});
    }
    void Initialize(uint8_t *, uint32_t size) override { note('I', size); }
    void Reset() override { note('R', 0); }
    void Submit(const GSPrimitiveBatch &b) override { note('S', hashBytes(&b.vertices, sizeof(b.vertices), b.state.prim.type)); }
    bool SubmitNative(const GSNativeDraw &d) override
    {
        const bool refuse = (d.u & 1u) != 0u;
        note(refuse ? 'n' : 'N', hashBytes(&d.u, sizeof(d.u), d.triangleCount() * 31u + (d.compact ? 7u : 0u) + d.v));
        return !refuse;
    }
    void EndGameFrame(const GSGameFrame &f) override { note('E', f.id); }
    void FrameCamera(const GSGameFrame &f) override { note('C', f.id); }
    void LoadClut(const GSTex0Reg &, const GSTexClutReg &) override { note('L', 0); }
    void BeginTransfer(const GSTransferCommand &c) override { note('T', c.direction * 1000u + c.trxreg.rrw); }
    void UploadImage(const uint8_t *data, uint32_t n) override { note('U', hashBytes(data, n, n)); }
    void Flush() override { note('F', 0); }
    void TextureFlush() override { note('X', 0); }
    void Sync(GSSyncReason r) override { note('Y', uint64_t(r)); }
    PresentationFrame Present(const GSPresentationRequest &r) override
    {
        note('P', r.vsyncTick);
        PresentationFrame f;
        f.displayWidth = uint32_t(log.size());
        return f;
    }
    bool ClearFramebuffer(const GSContext &, uint32_t rgba) override { note('Z', rgba); return true; }
    uint32_t ConsumeLocalToHostBytes(uint8_t *, uint32_t n) override { note('H', n); return uint32_t(log.size()); }
    uint32_t ReadVram(uint32_t, uint32_t, uint32_t, uint32_t x, uint32_t) const override
    {
        const_cast<Recorder *>(this)->note('V', x);
        return uint32_t(log.size());
    }
    void WriteVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t v) override { note('W', v); }
    void SnapshotVram(std::vector<uint8_t> &) const override { const_cast<Recorder *>(this)->note('s', 0); }
    GSTransferSnapshot GetTransferSnapshot() const override
    {
        const_cast<Recorder *>(this)->note('G', 0);
        GSTransferSnapshot s;
        s.totalPixels = uint32_t(log.size());
        return s;
    }

private:
    bool m_slow;
};

// The same calls to any backend; returns how many answers were not "everything before me has arrived".
size_t drive(GSRasterBackend &b, size_t calls, uint32_t seed, size_t *reads = nullptr)
{
    std::mt19937 rng(seed);
    auto mesh = std::make_shared<ps2x::native::Batch>();
    mesh->gsVertices.resize(12);
    for (size_t i = 0; i < 12; ++i) { mesh->gsVertices[i].x = float(i); mesh->gsVertices[i].y = float(i * 3); }
    for (uint16_t i = 0; i + 2 < 12; ++i) mesh->gsTriangles.push_back({i, uint16_t(i + 1), uint16_t(i + 2)});
    size_t expected = 0, wrong = 0, nreads = 0;   // `expected`: entries the inner backend must hold by now
    std::vector<uint8_t> bytes(4096);
    for (size_t i = 0; i < calls; ++i)
    {
        const uint32_t r = rng() % 1000u;
        if (r < 600u)
        {
            GSNativeDraw d;
            d.mesh = mesh;
            d.compact = true;
            d.u = uint16_t(rng() % 64u);   // odd: refused
            d.v = uint16_t(i);
            d.triFirst = rng() % 4u;
            d.triCount = 1u + rng() % 6u;
            CHECK(b.SubmitNative(d) || (d.u & 1u));
            expected += 1u + ((d.u & 1u) ? d.triCount : 0u);
        }
        else if (r < 700u)
        {
            GSNativeDraw d;
            d.triangles.resize(1u + rng() % 3u);
            for (GSPrimitiveBatch &t : d.triangles) { t.vertexCount = 3; t.vertices[0].x = float(rng() % 640u); }
            d.u = uint16_t(rng() % 64u);
            const size_t n = d.triangles.size();
            b.SubmitNative(d);
            expected += 1u + ((d.u & 1u) ? n : 0u);
        }
        else if (r < 850u)
        {
            GSPrimitiveBatch p;
            p.vertexCount = 3;
            p.vertices[1].y = float(rng() % 448u);
            b.Submit(p);
            ++expected;
        }
        else if (r < 900u)
        {
            GSTransferCommand c;
            c.direction = 0;
            c.trxreg.rrw = rng() % 512u;
            b.BeginTransfer(c);
            const uint32_t n = 1u + rng() % uint32_t(bytes.size());
            for (uint32_t k = 0; k < n; ++k) bytes[k] = uint8_t(rng());
            b.UploadImage(bytes.data(), n);
            std::memset(bytes.data(), 0xEE, n);   // the stream must have kept its own copy
            expected += 2;
        }
        else if (r < 930u) { b.LoadClut(GSTex0Reg{}, GSTexClutReg{}); ++expected; }
        else if (r < 950u) { b.Flush(); b.Sync(GSSyncReason::Finish); expected += 2; }
        else if (r < 960u) { b.TextureFlush(); ++expected; }
        else if (r < 970u) { GSGameFrame f; f.id = i; b.FrameCamera(f); b.EndGameFrame(f); expected += 2; }
        else if (r < 985u)
        {
            ++nreads; ++expected;
            if (b.ReadVram(0, 0, 1, uint32_t(i), 0) != expected) ++wrong;
        }
        else if (r < 993u)
        {
            ++nreads; ++expected;
            GSPresentationRequest q;
            q.vsyncTick = i;
            if (b.Present(q).displayWidth != expected) ++wrong;
        }
        else if (r < 997u)
        {
            ++nreads; ++expected;
            if (b.GetTransferSnapshot().totalPixels != expected) ++wrong;
        }
        else
        {
            ++nreads; ++expected;
            GSTransferCommand c;
            c.direction = 1;   // a read-back: in order, at once
            b.BeginTransfer(c);
            ++expected;
            if (b.ConsumeLocalToHostBytes(nullptr, 4) != expected) ++wrong;
        }
    }
    if (reads) *reads = nreads;
    return wrong;
}
} // namespace

int main()
{
    const size_t kCalls = 100000;
    size_t reads = 0;
    // A refused native draw's triangles are drawn by the caller without the stream, by the stream with it: the
    // reference below is a caller that does what the GS front end does.
    {
        auto *rec = new Recorder(true);
        std::unique_ptr<GSRasterBackend> stream = makeRenderStreamBackend(std::unique_ptr<GSRasterBackend>(rec));
        const size_t wrong = drive(*stream, kCalls, 1234u);
        CHECK(wrong == 0u);
        stream->Sync(GSSyncReason::DebugReadback);   // everything drawn
        // the reference: the direct log with each refused draw's triangles after it
        Recorder ref(false);
        {
            // replay the same calls against a backend that does what the front end does with a refusal
            class AsFrontEnd final : public GSRasterBackend
            {
            public:
                explicit AsFrontEnd(Recorder &r) : m_r(r) {}
                void Initialize(uint8_t *v, uint32_t n) override { m_r.Initialize(v, n); }
                void Reset() override { m_r.Reset(); }
                void Submit(const GSPrimitiveBatch &b) override { m_r.Submit(b); }
                bool SubmitNative(const GSNativeDraw &d) override
                {
                    if (!m_r.SubmitNative(d))
                    {
                        GSNativeDraw whole = d;
                        whole.expand();
                        for (const GSPrimitiveBatch &t : whole.triangles) m_r.Submit(t);
                    }
                    return true;
                }
                void EndGameFrame(const GSGameFrame &f) override { m_r.EndGameFrame(f); }
                void FrameCamera(const GSGameFrame &f) override { m_r.FrameCamera(f); }
                void LoadClut(const GSTex0Reg &a, const GSTexClutReg &c) override { m_r.LoadClut(a, c); }
                void BeginTransfer(const GSTransferCommand &c) override { m_r.BeginTransfer(c); }
                void UploadImage(const uint8_t *d, uint32_t n) override { m_r.UploadImage(d, n); }
                void Flush() override { m_r.Flush(); }
                void TextureFlush() override { m_r.TextureFlush(); }
                void Sync(GSSyncReason r) override { m_r.Sync(r); }
                PresentationFrame Present(const GSPresentationRequest &r) override { return m_r.Present(r); }
                bool ClearFramebuffer(const GSContext &c, uint32_t v) override { return m_r.ClearFramebuffer(c, v); }
                uint32_t ConsumeLocalToHostBytes(uint8_t *d, uint32_t n) override { return m_r.ConsumeLocalToHostBytes(d, n); }
                uint32_t ReadVram(uint32_t a, uint32_t b, uint32_t c, uint32_t x, uint32_t y) const override { return m_r.ReadVram(a, b, c, x, y); }
                void WriteVram(uint32_t a, uint32_t b, uint32_t c, uint32_t x, uint32_t y, uint32_t v) override { m_r.WriteVram(a, b, c, x, y, v); }
                void SnapshotVram(std::vector<uint8_t> &o) const override { m_r.SnapshotVram(o); }
                GSTransferSnapshot GetTransferSnapshot() const override { return m_r.GetTransferSnapshot(); }
            private:
                Recorder &m_r;
            } front(ref);
            CHECK(drive(front, kCalls, 1234u, &reads) == 0u);
            ref.Sync(GSSyncReason::DebugReadback);
        }
        CHECK(rec->log.size() == ref.log.size());
        size_t differ = 0;
        for (size_t i = 0; i < std::min(rec->log.size(), ref.log.size()); ++i)
            if (!(rec->log[i] == ref.log[i])) { if (!differ) std::printf("first difference at %zu: %c against %c\n", i, rec->log[i].kind, ref.log[i].kind); ++differ; }
        CHECK(differ == 0u);
        std::printf("stream: %zu calls made, %zu reached the backend (reference %zu), differing %zu, reads %zu with a wrong view %zu\n",
                    kCalls, rec->log.size(), ref.log.size(), differ, reads, wrong);
    }
    // shutting down with calls waiting loses none
    {
        static std::vector<Entry> kept;
        struct Keeping final : public GSRasterBackend
        {
            Recorder r{true};
            ~Keeping() override { kept = r.log; }
            void Initialize(uint8_t *, uint32_t) override {}
            void Reset() override {}
            void Submit(const GSPrimitiveBatch &b) override { r.Submit(b); }
            void LoadClut(const GSTex0Reg &, const GSTexClutReg &) override {}
            void BeginTransfer(const GSTransferCommand &) override {}
            void UploadImage(const uint8_t *, uint32_t) override {}
            void Flush() override {}
            void TextureFlush() override {}
            void Sync(GSSyncReason) override {}
            PresentationFrame Present(const GSPresentationRequest &) override { return {}; }
            bool ClearFramebuffer(const GSContext &, uint32_t) override { return false; }
            uint32_t ConsumeLocalToHostBytes(uint8_t *, uint32_t) override { return 0; }
            uint32_t ReadVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) const override { return 0; }
            void WriteVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) override {}
            void SnapshotVram(std::vector<uint8_t> &) const override {}
            GSTransferSnapshot GetTransferSnapshot() const override { return {}; }
        };
        {
            std::unique_ptr<GSRasterBackend> stream = makeRenderStreamBackend(std::make_unique<Keeping>());
            GSPrimitiveBatch p;
            p.vertexCount = 3;
            for (int i = 0; i < 20000; ++i) stream->Submit(p);
        }
        CHECK(kept.size() == 20000u);
        std::printf("shutdown with calls waiting: %zu of 20000 arrived\n", kept.size());
    }
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
