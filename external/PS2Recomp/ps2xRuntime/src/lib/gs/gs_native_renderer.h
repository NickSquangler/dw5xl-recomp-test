// SPDX-License-Identifier: GPL-3.0-only
#pragma once
// DW5XL fork, issue 101 (modern renderer), phase 1 step 2: draws natively drawn VU1 batches (GSNativeDraw) with a
// Vulkan graphics pipeline into paraLLEl-GS's frame buffer, in order with the GS stream, every super sample included.
// Step 2 keeps the PS2's look: the game's own per-vertex colour, texture coordinates and fog, the GS texture
// function, alpha test, fog and blending; positions come from the 3D mesh. Draws are queued while consecutive and
// drawn together (one load, one render pass, one store) when anything else comes.
#include "runtime/gs/gs_backend.h"
#include "image.hpp"   // Vulkan::ImageHandle (Granite)
#include "query_pool.hpp"   // Vulkan::QueryPoolHandle (GPU times)
#include "buffer.hpp"       // Vulkan::BufferHandle (issue 105: the effect view's counters)
#include "runtime/native/native_scene.h"
#include "runtime/native/native_stage_objects.h"   // issue 136 M2
#include "runtime/native/native_stage_ground.h"    // issue 138
#include "gs_native_shadows.h"   // issue 106: shadow cascades
#include "gs_native_range.h"     // issue 123 step 0: the range census (DW5XL-DEBUG)
#include "gs_native_world.h"     // issue 123 steps 2-3: the static scene in world space
#include "gs_sky_lock.h"         // issue 144: one sky per battle

#include <cstdint>
#include <array>
#include <bitset>
#include <memory>
#include <string>
#include <deque>
#include <unordered_map>
#include <vector>

namespace Vulkan { class Device; class Image; class Buffer; class CommandBuffer; template <typename T> class IntrusivePtr; }
namespace ParallelGS { class GSInterface; }

namespace ps2x::gs
{
class GSTextureReplacer;
struct PackFlames;   // issue 122 (gs_pack_flames.h)
class NativeTaa;   // issue 101 M3 step 2 (gs_native_taa.h)
class NativeBloom;   // issue 111 (gs_native_bloom.h)
class NativeDenoise;   // issue 125 (gs_native_denoise.h)
class UiLayer;   // issue 103 step 4 (gs_ui_layer.h)

class NativeRenderer
{
public:
    // Issue 110 step 1: a cut-out caster: its texture and rule (native_shadow.frag CasterState)
    struct CasterState { uint32_t tex0, tex1, texa, regionU, regionV, rule, pad[2]; };
    explicit NativeRenderer(Vulkan::Device &device);
    ~NativeRenderer();

    // Queues the draw. false: its state is not supported natively; the caller draws its triangles as before
    // (after calling flush()). Texture data is read now, so later uploads cannot change what it draws.
    // Ok: queued (or nothing to draw). Flush: draw what is queued (flush()), then ask again. No: not drawable
    // natively (counted as refused): the caller draws it the PS2 way after flushing.
    enum class Add { Ok, Flush, No };
    // A decoded VU1 batch with its 3D mesh.
    Add add(const GSNativeDraw &draw, GSTextureReplacer *textures);
    // Scene pass (issue 101 phase 3): any GS triangle or sprite, as the GS got it.
    Add add(const GSPrimitiveBatch &prim, GSTextureReplacer *textures);
    // Issue 132: the file of draw states met (beside the pipeline cache), read at the first draw and appended to.
    void setPipelineKeyFile(const std::string &path);
    // Issue 109 step 4b: consecutive plain primitives with the same state, together (one state's checks once).
    // Issue 130 step 1: oneState = the caller compared every primitive's state byte for byte with the first's.
    Add add(const GSPrimitiveBatch *prims, size_t count, GSTextureReplacer *textures, bool oneState = false);
    // Issue 136 M2: one texture's stage objects (native_stage_objects.h): jobs whose vertices and triangles the GPU
    // makes at the flush (native_objects.comp), drawn as one indexed draw with `state` (scissor, offsets, tests, the
    // texture) and the look of `kind` (Prop: unlit, Building: lit). jobs' dst[0..2] are local to this draw; the
    // renderer sets their offsets, draw state and the Z limit. Flush: another stage's objects are queued.
    Add addObjects(const std::shared_ptr<const native::StageObjects> &objects, native::Kind kind, const native::Batch &look,
                   const GSDrawState &state, std::vector<native::ObjectJob> &jobs, uint32_t vertices, uint32_t indices,
                   GSTextureReplacer *textures);
    // Issue 138: the fine near ground's cells of one draw state (native_stage_ground.h GroundJobGroup), made by the
    // GPU at the flush (native_ground.comp) and drawn as one indexed draw; jobs' dst[0..2] are local to this draw.
    // Issue 146: can the stage ground be drawn from its weight map (it has one, the switch is on, and its first
    // floor texture with a material is found)? regs: the state every floor draw then takes.
    bool groundSplatState(GSTextureReplacer *textures, const native::StageGround &ground, const GSTexaReg &texa,
                          native::StageGroundRegs &regs);
    bool groundMixable(GSTextureReplacer *textures, uint64_t own, uint64_t ownClamp, uint64_t other, uint64_t otherClamp,
                       const GSTexaReg &texa);   // issue 141
    // base: the cells' first layer (its floor material's height map gives the relief).
    Add addGround(const native::Batch &look, const GSDrawState &state, const native::StageGroundRegs &base,
                  std::vector<native::GroundJob> &jobs, uint32_t vertices, uint32_t indices, GSTextureReplacer *textures);
    // Does an upload into this VRAM rectangle change texels (or a CLUT) that queued draws still have to read?
    bool readsTransferTarget(const GSTransferCommand &command) const;
    bool pending() const { return !m_draws.empty() || m_writeBackPages.any() || m_targetWriteBackPages.any() || m_fx.alone; }
    // Issue 103 step 1: a whole game frame follows (the frame queue): its record (camera) and its native batches.
    // The frame starts at its first draw (not at a clear sprite or a field change), and its shadow map is made from
    // ITS casters (in its own view space) instead of the last frame's.
    void beginCollectedFrame(const GSGameFrame &frame, const std::vector<const GSNativeDraw *> &meshes);
    void endCollectedFrame();
    // Draws everything queued (inside the GS stream, through GSInterface::native_draw).
    void flush(ParallelGS::GSInterface &gs);

    // Issue 101 M1 step 2: every frame buffer the renderer draws into keeps a high-resolution picture (and its Z)
    // between groups; VRAM gets it (resampled to paraLLEl-GS's samples) only when something else reads VRAM.
    // Writes every picture newer than VRAM back (call before paraLLEl-GS draws, reads VRAM or shows it).
    // keepShown: not the picture the window shows (it reaches VRAM only when something reads it there).
    // reason: who asks (native::Counters::WriteBack, counted per picture stored; issue 103 A2)
    void writeBack(ParallelGS::GSInterface &gs, bool keepShown = false, uint32_t reason = native::Counters::WbOther);
    // Only the pictures over these VRAM pages (what a reader needs); flushes the queue first.
    void writeBackPages(ParallelGS::GSInterface &gs, const std::bitset<512> &pages, uint32_t reason);
    // The window reads this display buffer from VRAM (no picture of it): its picture, if newer, goes there first.
    void writeBackDisplay(ParallelGS::GSInterface &gs, uint32_t fbp, uint32_t fbw, uint32_t psm, uint32_t width,
                          uint32_t height);
    bool hasNewerPictures() const { return m_dirtyPages.any(); }
    // An upload into these VRAM pages: pictures there are written back first, then reloaded from VRAM when used.
    void uploadInto(ParallelGS::GSInterface &gs, const GSTransferCommand &command);
    // Issue 135 step 6: true = every overlapped picture record has the queue drawn, as before the step
    // (the default; PS2X_UPLOAD_FLUSH=0 for the step's behaviour; tests set it)
    static void setUploadFlush(bool asBefore);
    // Issue 135 step 9 (default on; PS2X_FLUSH_BUFFERS=0 off): a flush uploads the queue's vertices and indices once
    // into the renderer's long-lived buffers and every run draws from its offset there; off: a copy per run into
    // Granite's pools (a new Vulkan buffer for every run above 4 KB).
    static void setFlushBuffers(bool on);
    static bool flushBuffers();
    static void setFlushChunkBytes(uint64_t bytes);   // tests: the size of a chunk (0: the default, 8 MB)
    static bool uploadFlushAsBefore();
    // paraLLEl-GS draws this (after writeBack): pictures under its frame and Z buffers read VRAM again when next used.
    void drawnElsewhere(const GSPrimitiveBatch &batch);
    // VRAM pages changed (a local copy, a reset): pictures there are read again when next used.
    void invalidatePages(const std::bitset<512> &pages);
    // High-resolution pixels per PS2 pixel (the RENDER SCALE until the RESOLUTION setting; PS2X_NATIVE_SCALE wins).
    void setScale(float kx, float ky) { m_scaleX = kx; m_scaleY = ky; }
    // M1: the high-resolution picture of a displayed frame buffer (width x height PS2 pixels from 0, 0), or null; k:
    // its pixels per PS2 pixel. The window shows it instead of paraLLEl-GS's scanout of VRAM.
    Vulkan::ImageHandle displayPicture(uint32_t fbp, uint32_t fbw, uint32_t psm, uint32_t width, uint32_t height,
                                       float &kx, float &ky);

    // PS2X_NATIVE_POSITIONS=ps2: positions from the PS2 output instead of the 3D mesh (A/B checks).
    static bool usePs2Positions();
    // Issue 103 step 3: the texture cache (PS2X_TEXTURE_CACHE; tests switch it)
    static bool textureCache();
    static void setTextureCache(bool on);
    static void setMeshJoin(bool on);
    static void setMeshIndexed(bool on);   // issue 135: decoded meshes drawn indexed (PS2X_MESH_INDEXED; tests)   // issue 135 step 2 (PS2X_MESH_JOIN; tests)

    struct Stats
    {
        uint64_t draws = 0, refused = 0, groups = 0, triangles = 0, shadowFrames = 0, aoFrames = 0, giFrames = 0;
        uint64_t runs = 0, drawCalls = 0;   // runs of draws with one pipeline state; Vulkan draw calls
    };
    const Stats &stats() const { return m_stats; }
    // DW5XL-DEBUG issue 105 (tests): the last effect view counters printed (native_apply_common.h kDepthMin ...)
    const std::array<uint32_t, 64> &lastViewStats() const { return m_lastViewStats; }

    // Exposed for tests: where sample s sits in the pixel (in pixels, 0 <= x, y < 1), as paraLLEl-GS's ubershader
    // lays out its super samples.
    static void samplePosition(uint32_t s, uint32_t xLog2, uint32_t yLog2, float &x, float &y);

    struct Vertex
    {
        float pos[4];      // GS pixel x, y (absolute), depth Z / 2^32, the draw state's index
        uint8_t color[4];
        float stqf[4];     // S, T, Q (U, V, 1 with FST), fog / 255
        float normal[4];
        float view[4];     // view-space position (shadows)
    };

private:
    struct Target
    {
        uint32_t fbp, fbw, fpsm, zbp, zpsm;
        bool operator==(const Target &o) const
        {
            return fbp == o.fbp && fbw == o.fbw && fpsm == o.fpsm && zbp == o.zbp && zpsm == o.zpsm;
        }
    };
    struct Draw;
    struct State;
    struct JoinMemo;                    // issue 135 step 2
    std::shared_ptr<JoinMemo> m_join;
    struct GroundInfo;   // issue 131
    struct Impl;
    Add addPrims(const native::Batch *mesh, const GSPrimitiveBatch *prims, size_t count,
                 const std::array<uint16_t, 3> *meshIndex, GSTextureReplacer *textures, bool oneState = false,
                 const GSDrawState *compactState = nullptr, const GSVertex *compactVertices = nullptr,   // issue 135
                 uint32_t vtxFirst = 0u, uint32_t vtxCount = 0xFFFFFFFFu, const GSNativeDraw *part = nullptr);   // (step 5a: its bounds)   // (step 3: the part of the mesh's vertices they use)
    void buildShadowFrame(const GSContext &c, const native::Batch &mesh, bool shadows, bool ao, bool gi);
    std::unique_ptr<Impl> m_impl;
    std::vector<Draw> m_draws;       // runs of draws that share their pipeline state
    // issue 109 step 7: the queued draws' vertices, one after the other (a run is a range of it); kept between groups
    // so that it does not grow again from nothing every time
    std::vector<Vertex> m_vertices;
    std::vector<uint32_t> m_indices;   // issue 135: indexed draws' triangles (vertex numbers from their run's first vertex)
    std::vector<State> m_states;     // the GS state of each queued draw (consecutive equal ones share an entry)
    bool m_splatValid = false;       // issue 146: the stage's per-texture records are in m_grounds from m_splatBase on
    uint32_t m_splatBase = 0;
    float m_splatWorld[3][4] = {};
    std::vector<GroundInfo> m_grounds;   // issue 131: the queued floor draws' materials (native_draw.frag GroundInfo)
    std::bitset<512> m_texPages;     // VRAM pages the queued draws read as textures or CLUTs
    std::bitset<512> m_writtenPages; // VRAM pages the queued draws write (colour, Z)
    std::bitset<512> m_dirtyPages;   // VRAM pages whose high-resolution picture is newer than VRAM
    std::bitset<512> m_writeBackPages;   // a draw reads VRAM under such pictures: those written back at the next flush
    // issue 103 A2: a draw into another buffer over these pictures' pages (its own picture would load them from
    // VRAM): written back at the next flush, all but the drawing buffer's own picture
    std::bitset<512> m_targetWriteBackPages;
    Target m_targetKeep{};
    void writeBackAsked(ParallelGS::GSInterface &gs);
    void writeBackOverlapping(ParallelGS::GSInterface &gs, const std::bitset<512> &pages, const Target *keep, uint32_t reason);
    bool m_copyTarget = false;       // a queued draw reads the picture it draws into: copied at the group's start
    // Issue 101 M3: the hook after the 3D scene, before the HUD (SMAA; shareable with other passes over the finished
    // scene). m_sceneBuffers: buffers drawn into in 3D since their scene passes last ran; m_sceneDoneFbp: the buffer
    // whose scene is complete, its passes run at the next group's start (before its draws: the HUD), ~0u none.
    // sceneDonePasses(): whether any pass wants the hook (no extra group when none does).
    std::vector<uint32_t> m_sceneBuffers;
    uint32_t m_sceneDoneFbp = ~0u;
    static bool sceneDonePasses();
    float m_scaleX = 1.0f, m_scaleY = 1.0f;   // the RESOLUTION setting's pixels per PS2 pixel
    uint32_t m_grid = 1;                      // the largest paraLLEl-GS sample grid seen
    uint32_t m_shownFbp = ~0u;                // the buffer whose picture the window shows
    // Issue 103: per buffer, whether everything drawn into it since it was last shown copies one other picture
    struct CopyState
    {
        uint32_t source = ~0u;
        bool broken = false, pending = false, displayed = false;
        double span[4] = {};   // the source texels covered (only the far corner is used)
    };
    std::unordered_map<uint32_t, CopyState> m_copies;
    // DW5XL-DEBUG issue 103 (perf): GPU timestamps of each group's passes, read when the GPU has them
    struct GpuMarks
    {
        Vulkan::QueryPoolHandle t[10];   // start, after load, shadow map start/end, draws start/end, shadows on the ground start/end, SMAA start/end
        float period = 1.0f;            // ns per tick
        bool writeBack = false;         // a picture written back (t[4], t[5] only)
        // issue 105 (A2): around bounce light (fx[0], fx[1]) and occlusion (fx[2], fx[3]); effectsOnly: a run of
        // its own (no group around it: a picture read, a frame's end, a write-back)
        Vulkan::QueryPoolHandle fx[16];  // (10, 11: around the traced reflections; issue 121: 12, 13 the sky pass, 14, 15 its bake)
         // issue 112: fx[4], fx[5] around the effect lights; issue 116: fx[6], fx[7]
                                         // around the ray-tracing scene's build, fx[8], fx[9] around the traced shadows
        bool effectsOnly = false;
    };
    std::deque<GpuMarks> m_gpuMarks;
    // DW5XL-DEBUG issue 105 (A1, PS2X_EFFECT_VIEW): the effect view's counters of each frame, copied to the host and
    // printed ([effect:view]) when the GPU has them
    struct ViewReadback
    {
        Vulkan::BufferHandle buffer;
        Vulkan::QueryPoolHandle done;
        int view = 0;
        uint32_t width = 0, height = 0;
        float kx = 1.0f, ky = 1.0f;
        uint64_t frame = 0;
    };
    std::deque<ViewReadback> m_viewReadbacks;
    ViewReadback m_skyDump;   // DW5XL-DEBUG issue 121 (PS2X_SKY_DUMP=<file.ppm>): the baked sky panorama, once
    void collectSkyDump();
    uint64_t m_viewFrames = 0;
    std::array<uint32_t, 64> m_lastViewStats{};
    void collectViewStats(bool wait);
    static bool gpuTimes();
    void collectGpuTimes();
    void storeTimed(const void *nativePass, void *surface, uint32_t reason);   // a ParallelGS::GSInterface::NativePass, an Impl::Surface
    void noteCopy(uint32_t fbp, uint32_t source, const double span[4]);
    static bool showCopySource();
    static bool keepBlobShadows();   // issue 103: PS2X_KEEP_BLOB_SHADOWS=1
    void updateDirtyPages();
    Target m_target{};
    // Issue 103 step 4 (PS2X_UI_LAYER): the 2D layer; the queued group is drawn into it too (all its draws are the
    // layer's), and starts it
    std::unique_ptr<UiLayer> m_ui;
    bool m_uiGroup = false, m_uiStart = false;
    int32_t m_rect[4] = {};   // x0, y0, x1, y1 (inclusive) of the queued draws
    Stats m_stats;

    // Issue 105 (A2, owner's option 1, 2026-12-15): occlusion and bounce light run over the whole 3D scene of a frame
    // (the characters and props drawn), before its HUD (gs_scene_phase.h), on the picture's own depth. Armed at the
    // frame's first character (its camera), run once at the earliest of: the HUD's first draw (at the start of its
    // group), a draw reading the picture (the present copy), the next frame's start, a write-back of the picture.
    struct EffectsFrame
    {
        bool armed = false;          // to run on this frame's scene picture
        bool atGroupStart = false;   // run at the start of the next group (the HUD's), into the same picture
        bool alone = false;          // run on their own at the next flush (nothing queued)
        uint32_t reason = 0;         // native::Counters::EffectsAt*
        uint32_t fbp = 0, fbw = 0, fpsm = 0;
        bool ao = false, gi = false;
        int view = 0;                // DW5XL-DEBUG issue 105: the effect debug view (native::Scene::EffectView)
        float ofx = 0, ofy = 0;
        float camera[6] = {};
        int32_t frame[4] = {};       // the scene's rectangle (the character's scissor): the picture covers it
        // Issue 112: EFFECT LIGHTS / FIRE LOOK NEW this frame, and the frame's effect draws (a listed texture:
        // fire, spark, musou), those of one effect merged (their screen boxes overlap): the lights and flame volumes
        bool lights = false, fire = false;
        const PackFlames *flames = nullptr;   // issue 122: the pack's flames (NEW FIRE draws them), null: noise volumes
        bool sun = false;   // issue 114: SKY NEW's light shafts and lens flare
        float light[3] = {}, lightColor[3] = {};
        // Issue 116: the effects traced this frame (native::Scene::RtEffect bits), the shadows' light (SHADOW ANGLE
        // applied, view space) and the game's ambient (0..1)
        uint32_t rt = 0;
        float shadowLight[3] = {}, ambient[3] = {};
        struct EffectDraw
        {
            int kind = 0;                        // 1 fire, 2 spark, 3 musou
            float box[4] = {};                   // GS pixels (XYOFFSET taken off): x0, y0, x1, y1
            double zSum = 0.0;                   // GS Z of the vertices (their average: the effect's depth)
            uint32_t vertices = 0;
            float color[3] = {};                 // the list's colour x the draws' vertex colour (sums, per vertex)
            float alpha = 0.0f;                  // the brightest vertex alpha (0..1, 0x80 = 1)
            float strength = 1.0f;
        };
        std::vector<EffectDraw> effects;
    };
    EffectsFrame m_fx;
    // issue 112: a draw with a listed effect texture joins the frame's effects (false: not one, or no camera)
    bool noteEffectDraw(const GSContext &c, const GSDrawState &s, const GSPrimitiveBatch *prims, size_t count,
                        bool sprite, GSTextureReplacer *textures, int &kind);
    // issue 112: the frame's effects as native_lights.comp reads them (20 floats each, nearest first); volumes: fires drawn as flames
    static uint32_t buildEffectLights(const EffectsFrame &fx, std::vector<float> &out, uint32_t &volumes);
    // issue 122: the pack's flames keep their random seed while the camera moves: a fire takes the seed of the
    // nearest fire of the frame before (in direction from the camera and depth), a new one a seed of its own
    struct FireSeed { float sx = 0, sy = 0, depth = 0, seed = 0; };
    std::vector<FireSeed> m_fireSeeds, m_fireSeedsBefore;
    uint64_t m_fireSeedFrame = ~0ull;
    uint32_t m_fireSeedNext = 0;
    void keepFireSeeds(std::vector<float> &records, uint32_t n);
    // the passes over that picture (a ParallelGS::GSInterface::NativePass, an Impl::Surface); group: the group's
    // GPU marks when run inside one (else they are timed on their own)
    void runEffects(const void *nativePass, void *surface, GpuMarks *group);
    void runEffectsAlone(ParallelGS::GSInterface &gs);
    bool effectsSurface(const void *surface) const;   // an Impl::Surface: the armed frame's picture?

    // Phase 2 shadows: the characters of one frame (field) cast the shadows of the next (their view-space triangles);
    // at the frame's first character group the ground gets them (the whole frame), then the characters receive them.
    struct ShadowFrame
    {
        bool valid = false;          // a shadow map for this frame (casters from the last one)
        bool groundPending = false;  // the ground passes still to do (the first group of the frame)
        bool ao = false;             // ambient occlusion on the ground
        bool gi = false;             // bounce light (screen-space global illumination) on the ground
        int view = 0;                // DW5XL-DEBUG issue 105: the effect debug view (native::Scene::EffectView)
        float rows[12] = {};         // view -> shadow map x, y (-1..1), depth (0..1)
        float range = 1.0f;          // the casters' depth range (view-space units), for the biases
        int32_t frame[4] = {};       // the frame's rectangle (the first draw's scissor)
        float ofx = 0, ofy = 0;
        float camera[6] = {};
        int cascades = 0;            // issue 106: SHADOW QUALITY MEDIUM and up: m_cascades holds the maps (0: LOW's map)
    };
    uint64_t m_field = ~0ull;
    uint64_t m_frameField = 0;    // the field of the latest batch when the current frame started
    uint32_t m_sceneFbp = ~0u;    // the frame buffer the characters are drawn into (~0: none seen yet)
    bool m_sceneClears = false;   // that buffer has been seen cleared: its clears mark the frames
    bool m_frameBuilt = false;   // this field's ground passes are set up (at its first character draw)
    // A2: the game frame being drawn and the one before (number, camera), from the game's frame routine
    native::Scene::GameFrame m_gameFrame, m_previousGameFrame;
    uint32_t m_recordsThisFrame = 0;   // records arrived since the frame started
    // xyzw per vertex, 3 per triangle: this frame's casters (characters; phase 3 also buildings, trees and fences),
    // last frame's, and those of last frame's that make this frame's shadow map (near the characters)
    std::vector<float> m_casters, m_shadowCasters, m_shadowDraw;
    // Issue 110 step 1: per caster vertex its texel coordinate (u, v), in step with the lists above; a cut-out caster's
    // w holds its rule's index + 1 into the states (0: solid). States of this frame's casters and of last frame's.
    std::vector<float> m_casterTexels, m_shadowCasterTexels, m_shadowDrawTexels, m_frameCasterTexels;
    std::vector<CasterState> m_casterStates, m_shadowCasterStates;
    // Issue 116 (RAY TRACING): this frame's decoded triangles as drawn (all kinds, the ground included; xyzw per vertex,
    // w: its state's index + 1, 0 untextured), their texel coordinates and states (every textured draw: a solid one has
    // bit 31 of its rule set), and the last frame's (for passes run at the next frame's start); batches: draws taken
    std::vector<float> m_rtVerts, m_rtTexels, m_rtPrevVerts, m_rtPrevTexels;
    // the ground's apart (its own shape, mask 2: bounce light only; the decoded ground does not lie exactly where the
    // drawn far ground is, so shadow and occlusion rays would find it over the ground itself)
    std::vector<float> m_rtGround, m_rtGroundTexels, m_rtPrevGround, m_rtPrevGroundTexels;
    // Issue 123 steps 2-3: the static scene in world space (gs_native_world.h); this frame's and the last frame's
    // static draws of admitted models (drawn as instances of the models' own acceleration structures (Impl::
    // worldBlas), not as triangles of the frame); the draw number within the current batch (part of a model's key);
    // the frame its camera was last known in (the cache is cleared after a while without one: another screen)
    WorldCache m_world;
    std::vector<WorldCache::Instance> m_rtInstances, m_rtPrevInstances, m_rtWorldScratch;
    std::vector<float> m_worldTexels;
    const native::Batch *m_worldLastMesh = nullptr;
    // Issue 136 M2: the queue's stage-object jobs (all of one stage) and the size of their output; m_standIn while a
    // draw's stand-in triangle goes through addPrims (it sets the draw up: no casters, ray tracing or joins)
    struct ObjectsQueue
    {
        std::shared_ptr<const native::StageObjects> objects;
        std::vector<native::ObjectJob> jobs;
        uint32_t vertices = 0, indices = 0;
    } m_objects;
    bool m_standIn = false;
    struct GroundSegment { uint32_t first = 0, count = 0; Vulkan::ImageHandle height; };   // one dispatch: jobs of one material
    std::vector<GroundSegment> m_groundSegments;
    std::vector<native::GroundJob> m_groundJobs;   // issue 138: the queue's fine ground cells (output in m_objects' buffers)
    uint32_t m_worldOrdinal = 0;
    uint64_t m_frameCameraSeq = 0;
    uint64_t m_worldPlacedFrame = 0;   // the frame (m_frameSeq + 1) whose drawn placements went into the cache
    // the cached placements out of the picture join the ended frame's shadow casters (shadow maps)
    void addWorldCasters();
    std::vector<float> m_rtScratch, m_rtScratchTexels;
    std::vector<CasterState> m_rtScratchStates;   // issue 123: the world cache's states, then the frame's   // both parts together, for the upload
    std::vector<CasterState> m_rtStates, m_rtPrevStates;
    uint32_t m_rtBatches = 0, m_rtPrevBatches = 0;
    // builds the frame's ray-tracing scene into the command buffer (a Vulkan::CommandBuffer), binds it and its data
    // at bindings 7..11 for the next dispatches; false: nothing to trace
    bool buildRtScene(void *command, const void *nativePass);
    // A2 step 2: pieces of ground seen this frame and in the last one (their model-to-view transforms): the last
    // frame's casters are moved by the camera's motion between the two before they make this frame's shadow map
    std::vector<native::WorldPiece> m_pieces, m_piecesBefore;
    // Issue 123 step 0 (DW5XL-DEBUG, PS2X_STATS): what a world-space cache of the static pieces would hold
    RangeCensus m_range;
    uint64_t m_rangeRecord = 0;   // the game frame record last used to place a frame's pieces
    // Issue 123 step 1: the cameras sent at the game's camera rebuild (Scene::FrameCamera): the newest one's
    // world-to-view and the one before it (the view the last frame's casters were drawn in); the last motion found
    // between two of them (to tell a camera one frame early from a wrong one)
    float m_frameCamera[3][4] = {}, m_frameCameraBefore[3][4] = {}, m_lastCameraMotion[3][4] = {};
    bool m_frameCameraValid = false, m_frameCameraBeforeValid = false, m_lastCameraMotionValid = false;
    float m_frameCameraScreen[16] = {};   // the newest camera's matrix as the game left it (to skip repeats)
    float m_cameraMotion[3][4] = {};      // this frame's motion from the last frame's view (valid: both cameras known)
    bool m_cameraMotionValid = false;
    // takes the cameras sent since the last call; 1: motion from the last frame's view to this one's, 0: the camera
    // did not change (motion = identity), -1: no usable pair
    int takeFrameCameras(const native::Camera &cam, float motion[3][4]);
    // Issue 103 step 1: a collected frame is being drawn; its first draw starts the frame; its casters (and their
    // farthest character depth) were taken from its batches before its draws; the shadow map is from this frame
    bool m_collected = false, m_collectedStart = false, m_shadowFromThisFrame = false;
    std::vector<float> m_frameCasters;
    float m_frameCharactersFar = 0;
    // world-to-view of the collected frame from the game's record (rows; valid when the record's screen matrix
    // splits into the batches' projection and a rigid view), and the frame before's (motion vectors, TAA later)
    float m_worldToView[3][4] = {}, m_previousWorldToView[3][4] = {};
    bool m_worldValid = false, m_previousWorldValid = false;
    float m_charactersFar = 0, m_shadowCharactersFar = 0;   // the farthest character vertex (view z) of each
    float m_light[3] = {};
    // Issue 114 (SKY NEW): the game's sky quad left out, to be drawn by the sky pass at its group's start
    struct SkyDraw
    {
        bool pending = false;
        uint32_t fbp = 0, fbw = 0, fpsm = 0;
        float ofx = 0, ofy = 0;
        int32_t rect[4] = {};   // GS pixels (inclusive)
    } m_skyDraw;
    // the last scene clear (an untextured, unblended sprite over a buffer's scissor) and whether nothing has been drawn
    // into that buffer since: the game draws its sky right after it; its colour is the stage's fog colour
    uint32_t m_clearFbp = ~0u;
    bool m_afterClear = false;
    float m_clearColor[3] = {};
    // the last frame's camera, light and rotation (the sky comes before this frame's first batch)
    struct SkyView
    {
        bool valid = false, rotation = false;
        float camera[6] = {};
        float viewToWorld[9] = {};   // columns: the view axes in the world
        float light[3] = {}, lightColor[3] = {}, ambient[3] = {};
        float fog[3] = {};
        bool fogKnown = false;
        int source = 0;   // issue 117: where the rotation came from: 1 the game's record, 2 a piece of ground
    } m_skyView;
    // Issue 117: the sky settled once per battle (mood, sun in the world, one rotation source), timed by fields;
    // issue 144: the mood and look fixed for the whole battle
    struct SkySettle
    {
        // issue 144: one sky per battle (gs_sky_lock.h): the battle and its mood, fixed after the first second
        native::SkyLock lock;
        bool sunHave = false, lastRotation = false;
        float sunWorld[3] = {};
        float lastViewToWorld[9] = {};
        int source = 0;
        uint64_t rotationKept = 0;
        // issue 121: the battle's sky panorama: its look and sun, the next row to bake (bakeRows: done), when it was
        // done (the fade-in), bakes started
        int bakeLook = -1, stage = -1;
        float bakeSun[3] = {};
        uint32_t bakeRow = 0;
        bool bakeDone = false;
        uint64_t bakeDoneField = 0, bakes = 0;
        float bakePhoto[3] = {};   // issue 144: the photo in this bake (1/0), its scale and its turn (radians)
    } m_skySettle;
    // issue 121: the sun disc the sky pass drew this frame (view space and up space) and the panorama's share, for the
    // light shafts and the lens flare at the HUD start (used once, then cleared)
    struct SkySun
    {
        bool valid = false;
        float view[3] = {}, up[3] = {};
        float share = 0.0f;
        float viewToWorld[9] = {};   // the sky's rotation (ray-traced reflections that miss show the sky)
    } m_skySun;
    void runSky(void *cmd, void *surface);
    ShadowFrame m_shadow;
    // Issue 106: shadow cascades (SHADOW QUALITY MEDIUM, HIGH, ULTRA; gs_native_shadows.h). The space their texels
    // snap in, fixed in the world: the collected frame's world-to-view from the game's record, else the last one moved
    // by the camera's motion (frames not collected: the frame queue off), else this frame's view (carried along by the
    // camera's motion from then on).
    shadows::Result m_cascades;
    // issue 109 step 6: m_cascades built on a helper thread from the frame's first character; m_shadowCasters stays with
    // it until finishCascades() (at the next flush, or the next frame's start)
    shadows::Builder m_cascadeBuilder;
    int m_cascadeQuality = 0;
    void finishCascades();
    float m_anchorToView[3][4] = {};
    bool m_anchorValid = false;
    uint32_t m_anchorKind = 2;   // 0 from the record, 1 moved by the camera's motion, 2 this frame's view
    uint64_t m_frameSeq = 0, m_anchorSeq = 0;   // renderer frames; the one the anchor was last set for
    void updateShadowAnchor(bool moved, const float motion[3][4]);
    void noteShadowLight(const native::Batch &mesh);   // DW5XL-DEBUG issue 110 step 0
    void shadowLight(const native::Batch &mesh, float out[3]) const;   // issue 110 step 2: SHADOW ANGLE applied
    // issue 145 (one sun): the light the surfaces and the sky use: the shadows' light (SHADOW ANGLE applied); an unlit
    // batch (no light) keeps none; one per batch and game frame (cached)
    void sunLight(const native::Batch &mesh, float out[3]) const;
    mutable float m_sunKey[9] = {};   // the light and camera it was worked out for (batches come from a pool)
    mutable uint64_t m_sunFrame = ~0ull;
    mutable float m_sun[3] = {};
    void buildCascades(const native::Batch &mesh, int quality);
    void drawCascadeMaps(Vulkan::CommandBuffer &cmd, const void *nativePass);   // a ParallelGS::GSInterface::NativePass
    void cascadeBlock(float *block) const;   // the cascades' part of the shadow block (ShadowBlock after params)
    // Issue 101 M3 step 2 (ANTI-ALIASING = TAA): the buffers' state (below); the resolve
    // waiting for the next group (the HUD's first draw: it runs before that group's draws); this frame's camera (the
    // first decoded batch drawn into m_taaCameraFbp) and the camera motion to the history's frame, found at the HUD
    std::unique_ptr<NativeTaa> m_taa;
    std::unique_ptr<NativeBloom> m_bloom;   // issue 111
    std::unique_ptr<NativeDenoise> m_denoise;   // issue 125: the traced shadows' and occlusion's denoiser
    uint32_t m_bloomCaptureFbp = ~0u;       // the buffer whose picture the next group's start copies (its first additive draw)
    std::vector<uint32_t> m_bloomClosed;    // buffers whose HUD started: no glow until opaque 3D (the next frame's scene)
    // per buffer: nothing yet this frame, 3D drawn since the last resolve, resolved this frame (once per renderer
    // frame: DW5 draws a 2D glow before its 3D additive effects and the HUD; a second resolve would blend the
    // history twice a frame)
    enum : uint8_t { TaaNone = 0, Taa3D = 1, TaaResolved = 2 };
    std::unordered_map<uint32_t, uint8_t> m_taaState;
    bool m_taaWasOn = false;
    uint32_t m_taaCameraFbp = ~0u, m_taaResolveFbp = ~0u;
    float m_taaCamera[8] = {};          // fx, fy, cx, cy, za, zb, ofx, ofy (this frame, so far)
    float m_taaResolveCamera[8] = {};   // ... of the frame waiting for its resolve
    bool m_taaResolveCameraValid = false, m_taaMotionKnown = false;
    float m_taaMotion[3][4] = {};       // its view space -> the history's
    // does this draw start the resolve (the first colour-changing 2D draw after 3D, once a frame: a frame of a buffer
    // starts at its clear, an untextured unblended sprite over its scissor, or the renderer's new frame)? Otherwise
    // notes 3D and the camera, and marks the draw for jitter. taaStartResolve: the draw is queued, the resolve runs at its group's start.
    void taaAdd(const native::Batch *mesh, const GSDrawState &s, Draw &d, bool clears, bool &resolveHere);
    void taaStartResolve(uint32_t fbp);
    // the camera's motion from this frame's view space back to the last frame's (TAA, issue 125's denoiser): the
    // game's records, else pieces of ground seen in both frames; source 0 records, 1 ground; false: unknown
    bool viewMotionBack(float out[3][4], int &source);
    // DW5XL-DEBUG issue 103 step 4 (census): PS2X_PICTURE_READ_TRACE=1 logs every accepted draw that samples a
    // buffer drawn into before (this frame or an earlier one): colour or Z, which buffer, the draw's shape, blend,
    // alpha test, where it writes and where it sits in the frame. One [picread:frame] line per renderer frame.
    // PS2X_PICTURE_READ_TRACE=2 also logs every draw ([picread:draw]).
    struct TraceBuffer
    {
        uint32_t base = 0, fbw = 0, psm = 0;   // base in blocks (256 bytes)
        bool z = false;
        std::bitset<512> pages;
        uint64_t frame = 0;                    // the renderer frame that last drew into it
        uint32_t lastDraw = 0;                 // its draw index in that frame
        int32_t rect[4] = {};                  // the area drawn (union, this frame)
    };
    void traceDraw(const GSContext &c, const GSDrawState &s, const native::Batch *mesh, const GSPrimitiveBatch *prims, size_t count,
                   const std::bitset<512> &texPages, bool readsPicture, const int32_t rect[4], bool writesColor, bool writesZ,
                   uint32_t fpsm, uint32_t zpsm);
    void traceFrameEnd();
    void traceNote(uint32_t base, uint32_t fbw, uint32_t psm, bool z, const int32_t rect[4], uint32_t index);
    void traceTransfer(const GSTransferCommand &command);   // uploads drop buffers; local copies from them are reads
    std::vector<TraceBuffer> m_traceBuffers;
    uint64_t m_traceFrame = 1;
    uint32_t m_traceDraws = 0, m_traceFirstCharacter = 0, m_traceLast3D = 0, m_traceReads = 0;
};
// Issue 103 step 1 (tests): world-to-view rows from a screen matrix and a batch projection
bool worldToViewFromScreenForTest(const float screen[16], const native::Camera &cam, float out[3][4]);
// Issue 103 step 4 (tests): how the renderer blends PS2 ALPHA (abe on): false if it does not take it; blend false:
// the colour replaced (writeColor) or kept
bool blendSetupForTest(uint64_t alpha, bool &blend, bool &writeColor, VkBlendFactor &src, VkBlendFactor &dst, VkBlendOp &op);
} // namespace ps2x::gs
