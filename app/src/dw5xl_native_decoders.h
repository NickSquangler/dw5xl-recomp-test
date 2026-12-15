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

}

namespace dw5xl::native_decoders
{
    void install();   // registers DW5's decoders with the runtime (done per disc by a game override; tests call it)
}
