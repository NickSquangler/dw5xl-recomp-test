#pragma once
// DW5XL fork, issue 101 (modern renderer), phase 1 step 1: the game's character/soldier batches as 3D meshes,
// read from the inputs of the VU1 program that draws them (decoded in phase 0, tools/debug/vu1_da28_check.py).
// Positions and normals are in the camera's view space (x right, y down, z = depth forward); the frame's
// projection maps them back to the PS2 screen exactly as the program does.
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

struct VU1State;

namespace ps2x::native
{
    // The PS2 projection: screen X = fx * x / z + cx, Y = fy * y / z + cy (GS pixels, before the 12.4 fixed
    // point), GS Z = za + zb / z.
    struct Camera
    {
        float fx = 0, fy = 0, cx = 0, cy = 0, za = 0, zb = 0;
    };

    struct Vertex
    {
        float pos[3];
        float normal[3];
        float uv[2];
        float color[4];  // phase 3, world programs: the vertex's own colour (0-255) before the program lights it
        bool noKick; // the strip's first two vertices: no triangle ends here (GS ADC)
    };

    // What a batch is (phase 3 adds the world: the battlefield's ground and its buildings).
    enum class Kind : uint8_t
    {
        Character = 0, // the character program (soldiers, officers, horses)
        Terrain = 1,   // the ground and hills
        Building = 2,  // walls, gates, towers
        Prop = 3,      // trees, fences, distant camps: no normals, colour = vertex colour * ambient (unlit)
        Weapon = 4,    // issue 110 step 3: spears and swords the characters carry (lit and shaded as characters)
    };

    // One run of a decoded program: the character program's textured, Gouraud-shaded, fogged, blended triangle
    // strip, or (phase 3) a world program's triangle list.
    struct Batch
    {
        Kind kind = Kind::Character;
        uint64_t field = 0;      // GS field counter when the run started
        uint32_t sequence = 0;   // order among this field's VU1 runs (the GS draws them in this order)
        Camera camera;
        float light[3] = {};     // light direction in view space (towards the light)
        float lightColor[3] = {};
        float ambient[3] = {};
        float maxColor[4] = {};  // the program's colour limit (vf29); w: the vertex alpha it sends (issue 101 phase 2)
        // Characters: colour = min(lightColor * max(N.L, 0) + ambient, maxColor) (0-255 units).
        // World (phase 3): colour = min(floor(vertex colour * (ambient + lightColor * max(N.L, 0))), 255).
        uint64_t header[8] = {}; // the program's 4 header qwords (GIF tag and A+D register writes) it sends first
        // A2 step 2, world programs: the run's model-to-view transform (rows of [rotation*scale | translation]) and a
        // key for its model-space data (its first vertices as sent), so one piece of ground found in two frames
        // gives the camera's motion between them. key 0: none.
        float modelToView[3][4] = {};
        uint64_t modelKey = 0;
        std::vector<Vertex> vertices;
    };

    // A2 step 2: the camera's motion between two frames, from pieces of the world (same modelKey) seen in both:
    // motion = M_now * inverse(M_before), so a view-space point of the earlier frame lands where the same world point
    // is in this one. Two or more shared pieces must agree (tolerance relative to the scene's size). false: no shared
    // piece, they disagree, or a transform does not invert.
    struct WorldPiece { uint64_t key; float modelToView[3][4]; };
    enum class MotionResult : uint8_t { Found, NoSharedPiece, Disagree, Singular };
    MotionResult frameMotion(const std::vector<WorldPiece> &before, const std::vector<WorldPiece> &now, float motion[3][4]);

    // Issue 103 step 1 (M1): decoders of a game's VU1 programs, registered by the game (DW5's: app/src/
    // dw5xl_native_decoders.cpp). match: is this run (code image, entry pc) one of its programs, and which kind;
    // cached per code generation by the decoder. decode: the run's inputs (data memory and registers at its start)
    // into a Batch; false: not decodable.
    // Issue 103 step 5: build (optional): the packet the program would send for a decoded run, made from its inputs
    // without running it (equal in what the GS uses: GIF tags, register values, ADC), and the CLIP register the run
    // leaves (later runs of other programs read it). With PS2X_SKIP_NATIVE_VU1=1 (Scene::skipVu1) such runs are not
    // executed: the built packet goes to the GS with the batch. false: the program runs.
    struct ProgramDecoder
    {
        bool (*match)(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration, Kind &kind) = nullptr;
        bool (*decode)(const uint8_t *vuData, const VU1State &state, Kind kind, Batch &out) = nullptr;
        bool (*build)(const uint8_t *vuData, const VU1State &state, Kind kind, const Batch &batch,
                      std::vector<uint8_t> &packet, uint32_t &clip) = nullptr;
    };
    void registerProgramDecoder(const ProgramDecoder &decoder);   // at start, before VU1 runs
    const ProgramDecoder *findProgramDecoder(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration, Kind &kind);

    // Issue 102 step 0: names of Counters::Refusal, for the census line
    inline const char *const kRefusalNames[] = {"empty", "mesh-shape", "vertex-count", "prim-mix", "frame-format",
                                                "aa1-pabe-dither-clamp", "date", "z-format", "blend", "texture-format",
                                                "clut-csm2", "texture-size", "mesh-data", "pipeline"};
    // Issue 103 A2: names of Counters::WriteBack (who asked for a high-resolution picture to be written back to VRAM)
    inline const char *const kWriteBackNames[] = {"texture", "gs-draw", "transfer-read", "local-copy", "upload",
                                                  "display", "cpu-read", "resize", "target", "other"};
    // DW5XL-DEBUG issue 101: where native drawing stops, counted for the [native:path] line of PS2X_STATS
    struct Counters
    {
        std::atomic<uint64_t> decoded[5] = {};    // runs decoded, by Kind
        std::atomic<uint64_t> decodeFailed{0};    // a recognised program whose inputs did not decode
        std::atomic<uint64_t> skipped[5] = {};    // issue 103 step 5: runs not executed (packet built), by Kind
        std::atomic<uint64_t> packets{0};         // XGKICK packets that reached the GS with a batch
        std::atomic<uint64_t> noTriangles{0};     // ... that drew no triangle
        std::atomic<uint64_t> kickMismatch{0};    // ... whose vertex count differed from the batch's
        std::atomic<uint64_t> kickSplits{0};      // issue 129: ... drawn as several draws (the GS state changed)
        std::atomic<uint64_t> accepted{0};        // ... drawn natively
        std::atomic<uint64_t> refused{0};         // ... refused by the renderer (then drawn the PS2 way)
        std::atomic<uint64_t> plain{0};           // scene pass: plain GS triangles/sprites drawn natively
        std::atomic<uint64_t> plainRuns{0};       // issue 109 step 4b: runs of them handed over together
        std::atomic<uint64_t> fallback{0};        // ... left to paraLLEl-GS (refused; ends the native group)
        std::atomic<uint64_t> groups{0};          // hand-overs: native groups drawn (load, draw, store)
        std::atomic<uint64_t> drawCalls{0};       // Vulkan draw calls of those groups
        // why groups ended: 0 another target or a texture the queue draws into, 1 the ground passes (first character),
        // 2 a draw left to paraLLEl-GS, 3 an upload into what the queue reads, 4 anything else (present, sync, readback)
        std::atomic<uint64_t> ended[5] = {};
        std::atomic<uint32_t> endReason{4};       // the reason of the next flush
        // shadow maps drawn, and the fewest / most caster triangles in one (a map per game frame, all of the last
        // frame's casters near the characters: a frame split in two shows as a small map)
        std::atomic<uint64_t> shadowMaps{0};
        // issue 101 M1: high-resolution pictures read from VRAM / written back to VRAM (each a full copy)
        std::atomic<uint64_t> pictureLoads{0}, pictureStores{0};
        std::atomic<uint64_t> shineDraws{0};      // character draws with a shine map (specular highlights)
        std::atomic<uint64_t> pbrDraws{0};        // issue 118: of them, with a .pbr map (SPECULAR PBR)
        std::atomic<uint64_t> parallaxDraws{0};   // issue 126: terrain draws with a height map (GROUND DEPTH)
        std::atomic<uint64_t> pictureTextures{0}, pictureCopies{0};
        // A2: game frames recorded by the game's frame routine (they reach the renderer in GS stream order), and the
        // renderer's frames (from scene clear to scene clear) that saw none, one or more of them arrive; records
        // dropped because nothing took them (8 waiting: another screen, NEW RENDERER off)
        std::atomic<uint64_t> gameFrames{0}, gameFramesDropped{0};
        std::atomic<uint64_t> framesWithoutRecord{0}, framesWithOneRecord{0}, framesWithMoreRecords{0};
        // A2 step 2: shadow maps whose casters were moved by the camera's motion (found), or not (no shared piece of
        // ground, pieces disagreeing, a transform that does not invert)
        std::atomic<uint64_t> shadowMotion[4] = {};
        std::atomic<uint64_t> recordsBeforeCharacters{0};
        // Issue 103 step 1, the frame queue: game frames collected whole (drawn after their record), collections
        // ended early (a read of VRAM or a reset; a picture shown from pages the queued work writes; settings), the
        // times collecting stopped for lack of records, and the calls held
        std::atomic<uint64_t> framesCollected{0}, splitByRead{0}, splitByDisplay{0}, splitOther{0}, collectStops{0};
        std::atomic<uint64_t> collectedCalls{0};
        // Issue 103 A1 (RT64-style queue): pictures shown while held calls wrote their pages (the window kept the
        // last finished picture), pictures that waited for a handed-over frame's writes to the shown buffer, and
        // records that waited for the render thread to finish the previous frame
        std::atomic<uint64_t> picturesAhead{0}, pictureWaits{0}, recordWaits{0};
        // shadow maps made from the drawn frame's own casters (collected frames; the others use the last frame's,
        // moved by shadowMotion); collected frames whose record gave a rigid world-to-view with the batches'
        // projection, or not; and whether a piece of ground was drawn in world coordinates (diagnostic)
        std::atomic<uint64_t> shadowsFromThisFrame{0}, worldFromRecord{0}, worldNotFromRecord{0};
        std::atomic<uint64_t> groundInWorld{0}, groundNotInWorld{0};
        // issue 103 (owner: menus at full resolution): pictures of a copy-only buffer taken from its source, and
        // fields shown that way
        std::atomic<uint64_t> shownCopies{0}, shownFromSource{0};
        // issue 103: the game's round blob-shadow triangles left out because SHADOWS draws real ones
        std::atomic<uint64_t> blobShadowsSkipped{0};
        // DW5XL-DEBUG issue 103 (perf): GPU time of the native passes (ns, totals): loading pictures from VRAM, the
        // shadow map, the ground effects and copies, the draws, writing pictures back; and the groups timed
        std::atomic<uint64_t> gpuNs[5] = {}, gpuGroups{0};
        // Issue 101 M3: SMAA passes over a picture (one per game frame in battle, before the HUD), and their GPU time
        std::atomic<uint64_t> aaPasses{0}, gpuAaNs{0};
        // Issue 105 (A2): GPU time of occlusion and bounce light (ns, totals; no longer in gpuNs[2]), and where the
        // passes ran: at the HUD, before a draw reading the scene, at the next frame's start, at a write-back
        enum EffectsAt : uint32_t { EffectsAtHud = 0, EffectsAtRead, EffectsAtFrameEnd, EffectsAtWriteBack, EffectsAtCount };
        std::atomic<uint64_t> gpuAoNs{0}, gpuGiNs{0}, effectsAt[EffectsAtCount] = {};
        // Issue 101 M3 step 2 (TAA): resolves (one per game frame in battle, before the HUD), those without a usable
        // history (first frame, a new picture size, reprojected off the picture), the camera motion each used (0 the
        // game's records (frame queue), 1 pieces of ground seen in both frames, 2 none: the history taken where it is),
        // depth saved before the game's mid-frame Z reset, and the resolve's GPU time (ns; part of the effects share)
        std::atomic<uint64_t> taaPasses{0}, taaNoHistory{0}, taaMotion[3] = {}, taaDepthSaves{0}, gpuTaaNs{0};
        // issue 111: bloom: pictures copied at a frame's first additive 2D draw, glows added, GPU time of both
        std::atomic<uint64_t> bloomCaptures{0}, bloomPasses{0}, bloomDropped{0}, gpuBloomNs{0};
        // issue 112: draws with a listed effect texture (fire, spark, musou), the lights they made (draws of one effect
        // merged), lights left out over the cap, fire draws replaced by a volume, passes run and their GPU time
        std::atomic<uint64_t> effectDraws[4] = {}, effectLights{0}, effectLightsCapped{0}, fireVolumes{0},
            fireDrawsSkipped{0}, effectLightPasses{0}, gpuLightsNs{0};
        // issue 114: the game's sky quads left out (SKY NEW), sky passes drawn, of them with the world's rotation
        std::atomic<uint64_t> skyDraws{0}, skyPasses{0}, skyWithRotation{0}, sunPasses{0};
        // issue 121: GPU ns of the sky pass and of its once-per-battle bakes (atmosphere table, cloud panorama), bakes done
        std::atomic<uint64_t> gpuSkyNs{0}, gpuSkyBakeNs{0}, skyBakes{0}, skyBakeBands{0};
        // issue 116: ray-tracing scenes built, their triangles and decoded batches, the frames' traced passes by effect
        // (shadows, occlusion, lights, bounce, reflections), scenes missing (RT on but nothing to trace), GPU time
        std::atomic<uint64_t> rtScenes{0}, rtTriangles{0}, rtBatches{0}, rtPasses[5] = {}, rtEmpty{0}, gpuRtBuildNs{0}, gpuRtNs{0}, gpuRtReflectNs{0};
        // issue 125: the denoiser of the traced shadows (0) and occlusion (1): passes, ones without history, frames
        // without the camera's motion, GPU time
        std::atomic<uint64_t> rtDenoisePasses[3] = {}, rtDenoiseFresh{0}, rtDenoiseNoMotion{0}, gpuDenoiseNs{0};
        // Issue 103 step 3, the texture cache: lookups served by a decoded image (hits), textures decoded new (misses)
        // or again after their VRAM pages or palette changed (stale), decode dispatches, and the images kept (entries,
        // bytes); evicted: dropped to stay under the memory budget
        std::atomic<uint64_t> texHits{0}, texMisses{0}, texStale{0}, texDecodes{0}, texEvicted{0};
        std::atomic<uint64_t> texEntries{0}, texBytes{0};
        std::atomic<uint64_t> shadowCastersMin{~0ull}, shadowCastersMax{0};
        // Issue 106 ([native:shadow], gsrender "shadow maps"): the last frame's SHADOW QUALITY and maps (LOW: 1), each
        // map's texel (view units) and caster triangles; totals of caster triangles no map drew while inside the view
        // (LOW: beyond 1.5 x the farthest character; cascades: none expected) and beyond the last cascade; cascade
        // frames whose texels snapped in the world from the game's record, carried by the camera's motion, or in a
        // space started from that frame's view; GPU time of the shadows on the ground (ns)
        std::atomic<uint32_t> shadowLevel{0}, shadowCascades{0};
        std::atomic<float> shadowTexel[4] = {};
        std::atomic<uint64_t> shadowCasters[4] = {};
        std::atomic<uint64_t> shadowLeftOut{0}, shadowBeyond{0}, shadowSnap[3] = {}, gpuShadowApplyNs{0};
        // DW5XL-DEBUG issue 110 step 0: the last shadow light in world coordinates (x1000; known when the frame record's
        // camera splits), and the caster batches, those with see-through textures (alpha test or blend) among them
        std::atomic<int32_t> shadowLightWorld[3] = {};
        std::atomic<uint32_t> shadowLightKnown{0};
        std::atomic<uint64_t> casterBatches{0}, casterCutout{0};
        std::atomic<uint32_t> refuseLine{0};      // the renderer's last refusal (source line)
        // Issue 102 step 0 (census, PS2X_STATS line [native:census]): what still needs paraLLEl-GS in normal play
        enum Refusal : uint32_t
        {
            RefuseEmpty, RefuseMesh, RefuseShape, RefusePrim, RefuseFrameFormat, RefuseAaPabeDither, RefuseDate,
            RefuseZFormat, RefuseBlend, RefuseTexFormat, RefuseClutCsm2, RefuseTexSize, RefuseMeshData,
            RefusePipeline,   // issue 132: the draw's pipelines still compiling off the GS worker
            RefuseCount
        };
        std::atomic<uint64_t> refusedBy[RefuseCount] = {};
        std::atomic<uint64_t> transfers[3] = {};        // host to local (uploads), local to host (read-backs), local to local
        std::atomic<uint64_t> transferFormats[6] = {};  // CT32, CT24, CT16/16S, 8-bit, 4-bit, other (destination, or source of read-backs)
        std::atomic<uint64_t> clutLoads{0}, cpuVramReads{0};   // palette loads; whole-VRAM reads (snapshots, ReadVram)
        // Issue 103 A2: pictures written back to VRAM, by who asked (each picture stored counts once; together they
        // are pictureStores): a draw's texture under a newer picture that is not read from the picture itself, a draw
        // left to paraLLEl-GS, a local->host transfer, a local->local copy, an upload into a picture, the scanout of
        // a display buffer without a picture, a CPU read of VRAM (snapshot, ReadVram, CPU display conversion), a
        // picture re-made at another size/scale/Z buffer, a draw into another
        // buffer over a picture's pages, anything else (status reads, settings, save states)
        enum WriteBack : uint32_t
        {
            WbTexture, WbGsDraw, WbTransferRead, WbLocalCopy, WbUpload, WbDisplay, WbCpuRead, WbResize,
            WbTarget, WbOther, WbCount
        };
        std::atomic<uint64_t> writeBacks[WbCount] = {};
        std::atomic<uint64_t> replayRecord{0};   // DW5XL-DEBUG: the record dw5xl_gsrender is replaying (0 in the game)
        std::atomic<uint64_t> shownPicture{0}, shownScanout{0}, shownCpu{0};   // pictures the window got: native, paraLLEl scanout, CPU conversion
        std::atomic<uint64_t> twoCircuits{0}, displayOffsets{0};               // presentations with both circuits / DBX,DBY
        std::atomic<uint32_t> lastKicks{0}, lastVertices{0};   // the last mismatch
    };
    Counters &counters();

    // The batches of recent fields, for the renderer (thread safe; written by the VU1 thread).
    class Scene
    {
    public:
        static Scene &instance();
        static bool enabled();    // PS2X_NATIVE_SCENE=1 (record meshes) or 2 (draw them natively); default off
        static bool drawNative(); // PS2X_NATIVE_SCENE=2, or PC SETTINGS -> NEW RENDERER
        static void setDrawNative(bool on);   // live: the next character batches go one way or the other
        // Issue 103 step 5: natively drawn runs whose program has a builder are not executed (PS2X_SKIP_NATIVE_VU1=1;
        // default off): the program's packet is built from the decoded inputs instead
        static bool skipVu1();
        static void setSkipVu1(bool on);
        // Phase 2: the native renderer lights characters per pixel (the program's formula, at every pixel); default on
        static bool perPixelLighting();
        static void setPerPixelLighting(bool on);
        // Specular highlights on characters' textures that have a shine map (needs per-pixel lighting; default on).
        // specularMax: what the strongest map value adds at most, as a share of full brightness (PS2X_SPECULAR_MAX,
        // default 0.35).
        static bool specular();
        static void setSpecular(bool on);
        // Issue 118 (SPECULAR PBR): PBR shading with the textures' .pbr maps (roughness, metalness, normal), the
        // shine maps read as PBR values where a texture has no .pbr map; needs specular() on.
        static bool specularPbr();
        static void setSpecularPbr(bool on);
        static float specularMax();
        // Phase 2: characters cast real-time shadows (default on)
        // Issue 106: SHADOW QUALITY 0 OFF, 1 LOW (one map, as phase 3), 2 MEDIUM (3 cascades, the default), 3 HIGH (4),
        // 4 ULTRA (4 at 4096 texels). shadows(): not OFF; setShadows(true) gives MEDIUM unless a level is already on.
        static bool shadows();
        static void setShadows(bool on);
        static int shadowQuality();
        // Issue 110 step 2: SHADOW ANGLE, the least height of the shadow light above the ground in degrees (0: GAME,
        // the game's character light as it is; 45 the default; 60)
        // Issue 111: BLOOM 0 OFF, 1 LOW, 2 MEDIUM, 3 HIGH (a glow from the frame's additive light effects)
        static int bloom();
        static void setBloom(int level);
        // Issue 126: GROUND DEPTH (parallax occlusion mapping on decoded terrain whose texture has a height map);
        // parallaxDepth: the relief's height in view units (PS2X_PARALLAX_DEPTH, default 4)
        static bool parallax();
        static void setParallax(bool on);
        static float parallaxDepth();
        // Issue 112: EFFECT LIGHTS (fire, hit sparks and musou effects light what is around them) and FIRE LOOK
        // (0 GAME: the game's flame pictures, 1 NEW: a ray-marched flame volume in their place)
        static bool effectLights();
        static void setEffectLights(bool on);
        static int fireLook();
        static void setFireLook(int look);
        // Issue 114: the battle sky: 0 the game's picture, 1 the new sky (procedural, sun at the game's light)
        static int skyMode();
        static void setSkyMode(int mode);
        // Issue 121: the battle's stage (the game's stage byte; -1 unknown, e.g. replays), for sky_stages.txt
        static int skyStage();
        static void setSkyStage(int stage);
        // Issue 116: RAY TRACING (default off): the existing effects traced against the frame's decoded geometry where
        // the GPU can (ray query). The mask holds each effect's own switch (dw5xl.ini rt_shadows ... rt_reflections,
        // default all on); rayTraced(effect): RAY TRACING on, the effect's switch on, the GPU able, NEW RENDERER on.
        enum RtEffect : uint32_t { RtShadows = 1u, RtOcclusion = 2u, RtLights = 4u, RtBounce = 8u, RtReflections = 16u, RtAll = 31u };
        static bool rayTracing();
        static void setRayTracing(bool on);
        static uint32_t rayTracingMask();
        static void setRayTracingMask(uint32_t mask);
        static bool rayTracingSupported();          // set by the renderer once its device is known
        static void setRayTracingSupported(bool yes);
        static bool rayTraced(uint32_t effect);
        static float effectLightStrength();   // PS2X_EFFECT_LIGHT_STRENGTH, default 1
        // Issue 112 step 3: the effect lights' shadows (traced through the depth), ON by default with EFFECT LIGHTS
        static bool effectShadows();
        static void setEffectShadows(bool on);
        static int shadowAngle();
        static void setShadowAngle(int degrees);
        static void setShadowQuality(int quality);
        // Phase 2: ambient occlusion on what the GS drew before the characters (default on)
        static bool ambientOcclusion();
        static void setAmbientOcclusion(bool on);
        // Phase 2: one bounce of light between what is on screen (screen-space global illumination; default on)
        static bool globalIllumination();
        static void setGlobalIllumination(bool on);
        // DW5XL-DEBUG issue 105 (A1): the effect passes' debug view, PS2X_EFFECT_VIEW=ao|gi|depth|normal (dw5xl_gsrender
        // --effect-view): at the frame's first character group the picture gets that pass's own result instead of the
        // passes being applied (0 off, as without the switch: the passes as set). See EffectView.
        enum class EffectView : int { Off = 0, Occlusion = 1, Bounce = 2, Depth = 3, Normal = 4, Rim = 5 };   // rim: issue 113
        static EffectView effectView();
        static void setEffectView(EffectView view);
        static EffectView parseEffectView(const char *name);   // ao|gi|depth|normal|rim; anything else: Off
        static const char *effectViewName(EffectView view);
        // Issue 105 (A3): the strengths of occlusion (how much darker an enclosed pixel gets, default 1.2) and bounce
        // light (how much gathered light is added, default 4); PS2X_AO_STRENGTH / PS2X_GI_STRENGTH, dw5xl_gsrender
        // --ao-strength / --gi-strength (sample pictures for the owner's pick)
        static float aoStrength();
        static float giStrength();
        static void setEffectStrength(float ao, float gi);
        // Issue 101 M2: texture filtering of the native renderer: 0 as the PS2 (the game's filter, level 0 of HD
        // textures), else the game's and the HD textures' mip levels, trilinear, up to this many anisotropic taps
        // (2, 4, 8, 16; default 8)
        // Issue 101 A2: one game frame as the game's own frame routine finished it: its number and the camera that drew
        // it (the game's 4x4 matrices as stored, 16 floats each: world -> screen, projection with the camera's turn,
        // viewport). Recorded at the end of the game's frame routine and sent through the GS stream, so the renderer
        // finds it after every draw the game sent before that point.
        struct GameFrame
        {
            uint64_t id = 0;
            int camera = -1;
            float screen[16] = {}, projection[16] = {}, viewport[16] = {};
        };
        static void pushGameFrame(const GameFrame &frame);
        static bool popGameFrame(GameFrame &frame);
        static int textureFilter();
        static void setTextureFilter(int maxAnisotropy);
        // Issue 101 M3: ANTI-ALIASING of the native renderer's pictures, over the 3D scene before the HUD (see
        // NativeRenderer): 0 off (the picture as drawn), 1 SMAA (smaa passes, gs_native_renderer), 2 TAA (temporal: jittered 3D draws blended with the
        // earlier frames, gs_native_taa.h); default off
        static int antiAliasing();
        static void setAntiAliasing(int mode);
        // Issue 101 M1: RESOLUTION of the native renderer's pictures: 0 NATIVE (the window's picture area, in screen
        // pixels; the default), 1 1080p, 2 1440p, 3 4K (2160 lines), 4 PS2 (the game's own size)
        static int resolution();
        static void setResolution(int mode);
        // the window's picture area in screen pixels (the window code, every frame)
        static void setWindowPicture(float width, float height);
        // pixels per PS2 pixel, across and down, for a displayed picture of width x height PS2 pixels (1 .. 16)
        static void pictureScale(uint32_t width, uint32_t height, float &kx, float &ky);
        // Phase 3: the terrain and the buildings go through the native renderer too (default on; with NEW RENDERER)
        static bool nativeTerrain();
        static void setNativeTerrain(bool on);
        static bool nativeBuildings();
        static void setNativeBuildings(bool on);
        static bool nativeProps();   // trees and fences
        static void setNativeProps(bool on);
        void add(Batch &&batch);
        // The batches of the latest field that has ended (moved out); false when there is none new.
        bool takeCompletedField(std::vector<Batch> &out, uint64_t &field);
        uint64_t batchesSeen() const { return m_seen; }

    private:
        std::mutex m_lock;
        std::vector<Batch> m_current, m_completed;
        uint64_t m_currentField = UINT64_MAX, m_completedField = UINT64_MAX;
        bool m_completedFresh = false;
        uint32_t m_sequence = 0;
        uint64_t m_seen = 0;
    };
} // namespace ps2x::native
