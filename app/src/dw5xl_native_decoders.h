#pragma once
// Issue 103 step 1 (M1): DW5's VU1 program decoders for the fork's renderer (see dw5xl_native_decoders.cpp). The
// runtime reaches them through native::registerProgramDecoder; tests call them directly.
#include "runtime/native/native_scene.h"

namespace ps2x::native
{
    // Is this the character program, entered at its start (VU1 code image, entry pc)? Cached per code image.
    bool isCharacterProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration);

    // Decodes one run from the VU1 data memory and registers at its start. false: not decodable.
    bool decodeCharacterBatch(const uint8_t *vuData, const VU1State &state, Batch &out);

    // Phase 3: is this one of the world programs whose inputs are decoded (the terrain program entered at 0x0800,
    // two building programs at 0x2400, the trees and fences program at 0x0800)? kind: which. Cached per code image.
    bool isWorldProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration, Kind &kind);

    // Phase 3: decodes one run of a world program (tools/debug/vu1_actor_check.py: at TOP a batch count, then per
    // batch a GIF tag, positions, normals, colours and texture coordinates; the clip matrix in vf1-vf4, the light
    // in vf5-vf7 (x), its colour in vf8, the ambient light in vf11; props have no normals and no light: colour =
    // floor(vertex colour * vf11)). false: not decodable.
    bool decodeWorldBatch(const uint8_t *vuData, const VU1State &state, Kind kind, Batch &out);

    // Issue 110 step 3: is this the weapons program (entry 0x0050 of the character program's microcode image: the
    // spears and swords the characters carry)? Cached per code image.
    bool isWeaponProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration);

    // Issue 110 step 3: decodes one run of the weapons program (see dw5xl_native_decoders.cpp). false: not decodable.
    bool decodeWeaponBatch(const uint8_t *vuData, const VU1State &state, Batch &out);

    // Issue 129: the ground-patch programs (the battlefield floor: cracked earth, dirt), recognised by their code; the
    // layouts are described at the decoder. Cached per code image.
    bool isGroundPatchProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration, Kind &kind);

    // Issue 129: decodes one run of a ground-patch program (kind Terrain: model-space grid points turned into view
    // space by the clip matrix vf1-vf4, colour = floor(vertex colour * vf11), no light; normals from the grid).
    bool decodeGroundPatchBatch(const uint8_t *vuData, const VU1State &state, Kind kind, Batch &out);

    // Issue 103 step 5: the packet the character program sends for a run, built from its inputs as the program
    // computes it (the 4 header quadwords as they are, then per vertex ST (u, v, vf2.z), RGBAQ (three lights, clamped
    // to vf29, alpha vf19.w), XYZF2 (clip position / w in 12.4, the w word: the vertex's flag word + vi10, or vi15 +
    // vi10 when the vertex is left out: behind vf2.w, or this or the previous vertex outside the guard band vf25.zw)),
    // and the CLIP register the program leaves (the last four vertices' clip flags). false: not buildable.
    bool buildCharacterPacket(const uint8_t *vuData, const VU1State &state, std::vector<uint8_t> &packet, uint32_t &clip);

}

namespace dw5xl::native_decoders
{
    void install();   // registers DW5's decoders with the runtime (done per disc by a game override; tests call it)
}
