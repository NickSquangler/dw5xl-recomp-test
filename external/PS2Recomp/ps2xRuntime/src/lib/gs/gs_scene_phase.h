#pragma once
// DW5XL fork, issue 105 (A2) and issue 101 M3: where a frame's 3D scene ends and its HUD starts, shared by the passes
// that belong between them (occlusion and bounce light; SMAA). DW5's battle frame (rec4, rec6): the scene in 3D
// (decoded meshes, STQ triangles), its additive glows as 2D sprites, then the HUD: the first draw in 2D (texels
// addressed as such, FST) that changes the colour other than by adding light (Cs * As + Cd). The frame record comes
// after the HUD, so it cannot mark the start.
#include "runtime/gs/gs_types.h"
#include <cstdint>

namespace ps2x::gs
{
// (A - B) * C + D with A = Cs, B = 0, D = Cd: light added (the battle's glows)
inline bool addsLight(const GSDrawState &s)
{
    const uint64_t a = s.context.alpha;
    return s.prim.abe && (a & 3u) == 0u && ((a >> 2) & 3u) == 2u && ((a >> 6) & 3u) == 1u;
}
// A draw that starts the HUD over a buffer drawn in 3D: 2D (FST), changing the colour, not adding light.
inline bool startsHud(const GSDrawState &s, bool writesColor)
{
    return s.prim.fst && writesColor && !addsLight(s);
}
} // namespace ps2x::gs
