// DW5XL fork, issue 101: VRAM access for the native renderer's load/store passes (paraLLEl-GS layout:
// single-rate copy, reference copy, then one copy per sample; see GSRenderer::init_vram and the ubershader's
// begin_tile/end_tile).
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
#include "data_structures.h"
#include "swizzle_utils.h"

layout(local_size_x = 8, local_size_y = 8) in;

layout(std430, set = 0, binding = 0) buffer VRAM32 { uint data[]; } vram32;
layout(std430, set = 0, binding = 1) buffer Scratch { uint data[]; } scratch;   // colour words, then depth floats

layout(push_constant) uniform Registers
{
	ivec2 base;        // first pixel of the rectangle
	uvec2 size;        // pixels
	uint fbp, fbw, fpsm;    // fbp in pages, fbw in 64-pixel units, PS2 format
	uint zbp, zpsm;         // zpsm 0x30.. ; zbp ~0u: no Z buffer
	uint num_samples;
	uint vram_words;        // words per VRAM copy
	uint write_color, write_z;   // store pass only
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

