#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
// DW5XL fork: the shadow maps are depth only. Issue 110 step 1: a cut-out caster (grass, leaves, fence slats, the
// characters' alpha-tested parts) leaves out the texels its own draw does not show: its alpha test (ATST, AREF), or
// for an alpha-blended draw without a test alpha under 0.5 (0x40). Texels from VRAM (native_texel.h), nearest.
#include "data_structures.h"
#include "swizzle_utils.h"
layout(location = 0) in vec2 vTexel;
layout(location = 1) flat in uint vState;
layout(std430, set = 0, binding = 0) readonly buffer VRAM { uint data[]; } vram;
// NativeRenderer::CasterState
struct CasterState
{
	uint tex0;       // TBP0 (14), TBW (6), PSM (6), TW (4)
	uint tex1;       // TH (4), CBP (14), CPSM (4), AEM (1)
	uint texa;       // TA0 (8), TA1 (8)
	uint region_u;   // MINU (10), MAXU (10)
	uint region_v;   // MINV (10), MAXV (10)
	uint rule;       // WMS (2), WMT (2), alpha test (1), ATST (3), AREF (8)
	uint pad0, pad1;
};
layout(std430, set = 0, binding = 1) readonly buffer States { CasterState s[]; } states;
layout(push_constant) uniform Registers { vec4 rows[3]; uint vram_words; } registers;
#include "native_texel.h"
int wrap(int v, uint mode, int size, uint region)   // GS wrap modes (as native_draw.frag)
{
	int lo = int(region & 1023u), hi = int((region >> 10u) & 1023u);
	if (mode == 0u) return v & (size - 1);
	if (mode == 1u) return clamp(v, 0, size - 1);
	if (mode == 2u) return clamp(v, lo, hi);
	return (v & lo) | hi;
}
void main()
{
	if (vState == 0u) return;   // solid
	CasterState st = states.s[vState - 1u];
	ivec2 size = ivec2(1) << ivec2(int((st.tex0 >> 26u) & 15u), int(st.tex1 & 15u));
	ivec2 p = ivec2(floor(vTexel));
	uint x = uint(wrap(p.x, st.rule & 3u, size.x, st.region_u)), y = uint(wrap(p.y, (st.rule >> 2u) & 3u, size.y, st.region_v));
	uint c = tx_decode(x, y, st.tex0 & 0x3fffu, (st.tex0 >> 14u) & 63u, (st.tex0 >> 20u) & 63u, (st.tex1 >> 4u) & 0x3fffu,
	                   (st.tex1 >> 18u) & 15u, st.texa & 255u, (st.texa >> 8u) & 255u, ((st.tex1 >> 22u) & 1u) != 0u,
	                   registers.vram_words * 4u - 1u);
	uint a = c >> 24u, ref = (st.rule >> 8u) & 255u;
	bool seen;
	if ((st.rule & 16u) != 0u)
	{
		switch ((st.rule >> 5u) & 7u)
		{
		case 0u: seen = false; break;
		case 1u: seen = true; break;
		case 2u: seen = a < ref; break;
		case 3u: seen = a <= ref; break;
		case 4u: seen = a == ref; break;
		case 5u: seen = a >= ref; break;
		case 6u: seen = a > ref; break;
		default: seen = a != ref; break;
		}
	}
	else
		seen = a >= 0x40u;
	if (!seen) discard;
}
