// Issue 101/103: one texel of a PS2 texture straight from VRAM (every format the native renderer draws, CLUTs read
// at CBP in the CSM1 layout), as RGBA8 packed in a uint. Shared by native_draw.frag (textures the cache does not
// hold) and native_texdecode.comp (issue 103 step 3: the texture cache decodes each texture once with this).
// Needs: data_structures.h, swizzle_utils.h, and `buffer ... { uint data[]; } vram;` declared before inclusion.
#ifndef NATIVE_TEXEL_H
#define NATIVE_TEXEL_H

uint tx_vram_byte(uint i) { return (vram.data[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu; }
uint tx_vram_half(uint i) { return (vram.data[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu; }

uint tx_expand16(uint c, uint ta0, uint ta1, bool aem)
{
	uint r = (c & 31u) << 3u, g = ((c >> 5u) & 31u) << 3u, b = ((c >> 10u) & 31u) << 3u;
	uint a = (c & 0x8000u) != 0u ? ta1 : ((aem && (c & 0x7fffu) == 0u) ? 0u : ta0);
	return r | (g << 8u) | (b << 16u) | (a << 24u);
}

// The CLUT entry straight from VRAM (CSM1 layout at CBP), 32 bits. mask: VRAM bytes - 1.
uint tx_clut(uint index, bool wide, uint cbp, uint cpsm, uint ta0, uint ta1, bool aem, uint mask)
{
	uint x, y;
	if (wide)
	{
		uint p = (index & ~0x18u) | ((index & 0x08u) << 1u) | ((index & 0x10u) >> 1u);
		x = p & 15u; y = p >> 4u;
	}
	else
	{
		x = index & 7u; y = index >> 3u;
	}
	if (cpsm == PSMCT32 || cpsm == PSMCT24)
		return vram.data[swizzle_PS2(x, y, cbp, 1u, PSMCT32, mask)];
	return tx_expand16(tx_vram_half(swizzle_PS2(x, y, cbp, 1u, cpsm, mask)), ta0, ta1, aem);
}

// The texel at (x, y) of the buffer at tbp / tbw in format psm.
uint tx_decode(uint x, uint y, uint tbp, uint tbw, uint psm, uint cbp, uint cpsm, uint ta0, uint ta1, bool aem, uint mask)
{
	uint c;
	if (psm == PSMT8)
		c = tx_clut(tx_vram_byte(swizzle_PS2(x, y, tbp, tbw, PSMT8, mask)), true, cbp, cpsm, ta0, ta1, aem, mask);
	else if (psm == PSMT4)
	{
		uint n = swizzle_PS2(x, y, tbp, tbw, PSMT4, mask);
		c = tx_clut((tx_vram_byte(n >> 1u) >> ((n & 1u) * 4u)) & 15u, false, cbp, cpsm, ta0, ta1, aem, mask);
	}
	else if (psm == PSMT8H)
		c = tx_clut(vram.data[swizzle_PS2(x, y, tbp, tbw, PSMCT32, mask)] >> 24u, true, cbp, cpsm, ta0, ta1, aem, mask);
	else if (psm == PSMT4HL)
		c = tx_clut((vram.data[swizzle_PS2(x, y, tbp, tbw, PSMCT32, mask)] >> 24u) & 15u, false, cbp, cpsm, ta0, ta1, aem, mask);
	else if (psm == PSMT4HH)
		c = tx_clut(vram.data[swizzle_PS2(x, y, tbp, tbw, PSMCT32, mask)] >> 28u, false, cbp, cpsm, ta0, ta1, aem, mask);
	else if (psm == PSMCT16 || psm == PSMCT16S)
		c = tx_expand16(tx_vram_half(swizzle_PS2(x, y, tbp, tbw, psm, mask)), ta0, ta1, aem);
	else
	{
		c = vram.data[swizzle_PS2(x, y, tbp, tbw, PSMCT32, mask)];
		if (psm == PSMCT24)
			c = (c & 0xffffffu) | (((aem && (c & 0xffffffu) == 0u) ? 0u : ta0) << 24u);
	}
	return c;
}

#endif
