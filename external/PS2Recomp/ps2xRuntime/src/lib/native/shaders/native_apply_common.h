// DW5XL fork, issue 101 phase 2: shared by the passes over what the GS has drawn (native_shadow_apply.comp,
// native_ao.comp): VRAM access in paraLLEl-GS's layout, the super sample positions, the game camera.
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
#include "data_structures.h"
#include "swizzle_utils.h"

layout(local_size_x = 8, local_size_y = 8) in;
layout(std430, set = 0, binding = 0) buffer VRAM32 { uint data[]; } vram32;

layout(push_constant) uniform Registers
{
	ivec2 base;
	uvec2 size;
	uint fbp, fbw, fpsm, zbp, zpsm, num_samples, vram_words;
	uint x_log2, y_log2;
	float ofx, ofy;                     // XYOFFSET in pixels
	float fx, fy, cx, cy, za, zb;       // the game camera (pixel = fx * x / z + cx - ofx; Z = za + zb / z)
	float ao_radius, ao_strength;       // native_ao.comp
	float gi_radius, gi_strength;       // native_gi.comp
	uint gi_step;                       // 0: gather the bounce light into the scratch buffer, 1: add it
} registers;

uint pixel_word(uint page, uint psm, uvec2 p)
{
	return swizzle_PS2(p.x, p.y, page * PGS_BLOCKS_PER_PAGE, registers.fbw, psm, registers.vram_words * 4u - 1u);
}
bool is24(uint psm) { return psm == PSMCT24 || psm == PSMZ24; }
// Z buffers: Z32/Z24 in 32-bit words, Z16/Z16S in 16-bit halves (pixel_word then indexes halves). plane: 0 the
// single-rate copy, 1 the reference flags, 2 + s sample s.
layout(std430, set = 0, binding = 0) buffer VRAM16 { uint16_t data[]; } vram16;
bool is16z(uint psm) { return psm == PSMZ16 || psm == PSMZ16S; }
uint z_full(uint psm) { return is16z(psm) ? 0xffffu : psm == PSMZ24 ? 0xffffffu : ~0u; }
uint z_read(uint zi, uint plane)
{
	if (is16z(registers.zpsm))
		return uint(vram16.data[zi + plane * registers.vram_words * 2u]);
	return vram32.data[zi + plane * registers.vram_words] & z_full(registers.zpsm);
}


vec2 sample_position(uint s)   // as NativeRenderer::samplePosition (the ubershader's layout)
{
	uint dim = 1u << registers.y_log2, sparse = registers.y_log2 - registers.x_log2, sx, sy;
	if (sparse == 2u)
	{
		sy = s & 7u;
		sx = ((s >> 3) << 2) + ((0x78u >> ((sy & 3u) * 2u)) & 3u);
	}
	else
	{
		sy = (s & 1u) + ((s >> 2) & 1u) * 2u;
		sx = ((s >> 1) & 1u) + ((s >> 3) & 1u) * 2u;
		if (sparse == 1u)
			sx = (sx << 1) + (sy & 1u);
	}
	return vec2(sx, sy) / float(dim);
}

// the view-space position of a GS pixel position with GS Z (z 0: nothing drawn there)
vec3 view_position(vec2 pixel, float depth)
{
	return vec3((pixel.x + registers.ofx - registers.cx) * depth / registers.fx,
	            (pixel.y + registers.ofy - registers.cy) * depth / registers.fy, depth);
}
float view_depth(uint z) { float fz = float(z) - registers.za; return z == 0u || fz <= 0.0 ? 0.0 : registers.zb / fz; }

