#pragma once
#include <functional>
struct GpuSharedPicture;   // issue 101 A3.3 (src/lib/gs/gs_gpu_picture.h)

#include "runtime/gs/gs_types.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace ps2x { class StateArchive; }
namespace ps2x::native { struct Batch; }

// DW5XL fork, issue 101 phase 1: one run of a natively drawn VU1 program. `triangles` are the PS2 triangles its
// GIF packet would have drawn (with their full draw state and per-vertex ST/Q/RGBA/fog), in order; `meshIndex`
// gives, for each triangle vertex, its vertex in `mesh` (the run's 3D mesh). A backend that cannot draw it
// natively returns false from SubmitNative and the triangles are drawn as before.
struct GSNativeDraw
{
    std::shared_ptr<const ps2x::native::Batch> mesh;
    std::vector<GSPrimitiveBatch> triangles;
    std::vector<std::array<uint16_t, 3>> meshIndex;
    // Issue 130 step 1: every triangle has triangles[0]'s state byte for byte (set by the front end's split, issue
    // 129); the renderer then skips its per-triangle state check. Recordings do not carry it (checked as before).
    bool oneState = false;
    // Issue 135 step 1, second half: the compact form. `triangles` and `meshIndex` are empty: every triangle has
    // `state`, its vertices are mesh->gsVertices picked by mesh->gsTriangles (which are the mesh indices too), with
    // the UV register's `u`, `v` in each. expand() makes the form above from it (for a backend that wants triangles:
    // a recording, the frame queue, a refused draw).
    bool compact = false;
    GSDrawState state{};
    uint16_t u = 0, v = 0;
    // Issue 135 step 3: the part of the mesh a compact draw takes (a run of vertex tags with one GS state): its
    // triangles in mesh->gsTriangles and the vertices they use (all of them by default)
    uint32_t triFirst = 0, triCount = 0xFFFFFFFFu;
    uint32_t vtxFirst = 0, vtxCount = 0xFFFFFFFFu;
    // Issue 135 step 5a: its part's pixel bounds as the VU1 thread worked them out with the mesh's drawVertices
    // (hasBound; `bad`: a triangle uses a vertex behind the eye: the renderer then works the vertices out itself)
    bool hasBound = false, boundBad = false;
    int32_t boundLo[2] = {}, boundHi[2] = {};
    const GSDrawState &firstState() const { return compact ? state : triangles.front().state; }
    size_t triangleCount() const;
    void expand();
};

// Issue 103 step 1: the game's frame record as the backend receives it (see native::Scene::GameFrame)
struct GSGameFrame
{
    uint64_t id = 0;
    int32_t camera = -1;
    float screen[16] = {}, projection[16] = {}, viewport[16] = {};
};

class GSRasterBackend
{
public:
    virtual ~GSRasterBackend() = default;

    virtual void Initialize(uint8_t *vram, uint32_t vramSize) = 0;
    virtual void Reset() = 0;

    virtual void Submit(const GSPrimitiveBatch &batch) = 0;
    virtual bool SubmitNative(const GSNativeDraw &draw)
    {
        (void)draw;
        return false;
    }
    // Issue 103 step 1: the game's frame record (frame number, camera matrices), in GS stream order after the frame's
    // packets (sent by the game's battle frame routine). Default: handed to the fork's renderer (native::Scene).
    virtual void EndGameFrame(const GSGameFrame &frame);
    // Issue 123 step 1: the camera the game's camera rebuild left (id = a running number, camera, screen; projection
    // and viewport unused), in GS stream order before the frame's 3D draws. Default: handed to the fork's renderer.
    virtual void FrameCamera(const GSGameFrame &camera);
    // Issue 103 step 1 (the frame queue, gs_frame_queue.h): a whole game frame follows, collected until its record:
    // `meshes` are its native batches in order (pointers valid until EndCollectedFrame). Then the frame's calls,
    // then EndCollectedFrame. Default: nothing.
    virtual void BeginCollectedFrame(const GSGameFrame &frame, const std::vector<const GSNativeDraw *> &meshes)
    {
        (void)frame;
        (void)meshes;
    }
    virtual void EndCollectedFrame() {}
    // Issue 135 step 7: a run of calls from one thread follows (the render stream's chunk), until EndCalls: a backend
    // with a lock of its own may hold it over the run instead of taking it per call. Calls that return an answer
    // (pictures, reads) are never inside a run. Default: nothing.
    virtual void BeginCalls() {}
    virtual void EndCalls() {}
    virtual void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) = 0;

    virtual void BeginTransfer(const GSTransferCommand &command) = 0;
    virtual void UploadImage(const uint8_t *data, uint32_t sizeBytes) = 0;

    virtual void Flush() = 0;
    virtual void TextureFlush() = 0;
    virtual void Sync(GSSyncReason reason) = 0;
    virtual PresentationFrame Present(const GSPresentationRequest &request) = 0;
    virtual bool PresentInto(const GSPresentationRequest &request, PresentationFrame &out)
    {
        out = Present(request);
        return true;
    }

    // Issue 023: end-of-field scanout. SubmitFieldScanout runs on the GS side in order with the game's GS work, at the
    // end of field request.vsyncTick, and starts reading that field; CollectFieldScanouts (window thread) turns the
    // finished reads into `out`, first waiting for the read of field `waitForField` if it is not UINT64_MAX; reads of
    // fields after `maxField` stay for a later call (issue 023 fix 2: a frame shows exactly the field it was given).
    // Renderers without it return false and the window reads at host time (Present/PresentInto).
    // Issue 101 A3.3 / 103 step 2: pictures go to the window on the GPU: `receiver` copies one into the window's
    // image (window thread). Only when the window presents on the renderer's own VkDevice (`windowDevice`, from
    // VulkanShare()); false: it keeps pixels.
    virtual bool SetGpuPictureReceiver(std::function<bool(struct GpuSharedPicture &)> receiver, uint64_t windowDevice)
    {
        (void)receiver; (void)windowDevice;
        return false;
    }

    // Issue 103 step 2: the renderer's Vulkan context and queue lock, for a window that presents on the same device
    // (gs_vulkan_share.h); null when the renderer has none to share.
    virtual std::shared_ptr<struct GSVulkanShare> VulkanShare() { return {}; }

    virtual bool SubmitFieldScanout(const GSPresentationRequest &request)
    {
        (void)request;
        return false;
    }
    virtual bool CollectFieldScanouts(PresentationFrame &out, uint64_t waitForField, uint64_t maxField = UINT64_MAX)
    {
        (void)out;
        (void)waitForField;
        (void)maxField;
        return false;
    }

    virtual bool ClearFramebuffer(const GSContext &context, uint32_t rgba) = 0;
    virtual uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) = 0;

    virtual uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const = 0;
    virtual void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) = 0;
    virtual void SnapshotVram(std::vector<uint8_t> &out) const = 0;
    virtual GSTransferSnapshot GetTransferSnapshot() const = 0;

    // DW5XL (issue 027): renderer state for save states (VRAM the renderer owns, register shadows, transfers).
    // Called on the EE executor at a quiet point after a flush. Renderers without support refuse.
    virtual void SerializeState(ps2x::StateArchive &archive);

    virtual void SetResolutionScale(uint32_t scale) { (void)scale; }
    virtual uint32_t GetResolutionScale() const { return 1; }
    // Anti-aliasing samples per output pixel, independent of the output scale.
    virtual void SetAASamples(uint32_t samples) { (void)samples; }
    virtual uint32_t GetAASamples() const { return 1; }
    void setResolutionScale(uint32_t scale) { SetResolutionScale(scale); }
    uint32_t getResolutionScale() const { return GetResolutionScale(); }
};
