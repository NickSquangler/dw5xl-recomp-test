#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_nonuniform_qualifier : require
#include "data_structures.h"
#include "swizzle_utils.h"
// The GS's texture function, fog, alpha test and output for one natively drawn batch (see native_draw.vert).
layout(location = 0) noperspective in vec4 vColor;
layout(location = 1) noperspective in vec4 vSTQF;
layout(location = 2) in vec3 vNormal;
layout(location = 3) in float vNormalLength;
layout(location = 4) in vec3 vView;
layout(location = 5) flat in uint vState;
layout(location = 6) noperspective in vec4 vViewQ;   // issue 131 (native_draw.vert)

// The HD replacements of the group (flags bit 20; the draw's index in pad2[0]), sampled with the run's sampler
layout(set = 0, binding = 0) uniform sampler uHdSampler;
layout(set = 1, binding = 0) uniform texture2D uHd[];
#define HD_TEXTURE sampler2D(uHd[nonuniformEXT(ST.pad2[0])], uHdSampler)
layout(set = 0, binding = 5) uniform sampler uShineSampler;   // shine maps (specular highlights): trilinear
#define SHINE_MAP sampler2D(uHd[nonuniformEXT(ST.pad2[1] & 0xffffu)], uShineSampler)
#define HEIGHT_MAP SHINE_MAP   // issue 126 (flag 15): the height map, in the shine map's slot (terrain has no shine map)
layout(set = 0, binding = 1) uniform sampler2D uShadow;   // phase 2: the characters' shadow map (flags bit 17)
#define SHADOW_CMP_BINDING 6
#include "native_shadow_cascades.h"   // issue 106: the shadow block (binding 2) and SHADOW QUALITY's cascades

float shadow_lit()   // 1 in the light, 0 fully in a shadow
{
	if (shadow.cascade.x > 0.5)
		return shadow_cascades_lit(vView, true);
	vec4 p = vec4(vView, 1.0);
	vec3 l = vec3(dot(shadow.rows[0], p), dot(shadow.rows[1], p), dot(shadow.rows[2], p));
	if (any(greaterThan(abs(l.xy), vec2(1.0))))
		return 1.0;
	vec2 uv = l.xy * 0.5 + 0.5;
	float covered = 0.0;
	for (int dy = -1; dy <= 1; dy++)
		for (int dx = -1; dx <= 1; dx++)
			{
			float m = textureLod(uShadow, uv + vec2(dx, dy) * shadow.params.z, 0.0).r;   // 1: no character there
			covered += m < 0.99999 && m < l.z - shadow.params.w ? 1.0 : 0.0;
		}
	return 1.0 - covered / 9.0;
}

layout(std430, set = 0, binding = 3) readonly buffer VRAM { uint data[]; } vram;

// One draw's GS state (NativeRenderer's DrawState).
struct DrawState
{
	uint flags;         // bit 0 TME, 1-2 TFX, 3 TCC, 4 FGE, 5 FST, 6 ATE, 7-9 ATST, 10 FBA, 11-12 WMS, 13-14 blend
	                    // factor (0 As, 2 FIX), 16 per-pixel lighting, 17 shadows, 18 world lighting (the vertex
	                    // colour is the program's input colour), 19 world drawn after the ground pass: shadowed as the
	                    // ground is, 20 HD replacement bound, 21 bilinear, 22-23 WMT, 24 texture filtering (M2), 25 the
	                    // texture is a high-resolution picture of a frame buffer (M1; bound like an HD replacement), 26 a
	                    // shine map (specular highlights; pad2[1]: its index in uHd (16 bits), strength (16 bits)), 28
	                    // texels from the texture cache (issue 103: decoded images in the HD array), 29 the texture
	                    // cache's image with its mip levels, filtered by the GPU (issue 103 M3); their slot: region_u
	                    // bits 20-31; 27 a 1:1 sprite (FST, one texel per PS2 pixel): texel-aligned (see main);
	                    // issue 118: 30 PBR shading (SPECULAR PBR), 31 the shine map is a .pbr map; issue 126: 15
	                    // parallax (GROUND DEPTH; pad2[1]: the height map's index (16 bits), the relief's height x 256)
	uint alpha_ref;
	float fix;          // FIX / 128
	uint fog_color;
	vec2 texel_scale;   // 1 / (texture size * 16)
	uint tex0;          // TBP0 (14), TBW (6), PSM (6), TW (4)
	uint tex1;          // TH (4), CBP (14), CPSM (4), AEM (1)
	uint texa;          // TA0 (8), TA1 (8)
	uint region_u;      // MINU (10), MAXU (10)
	uint region_v;      // MINV (10), MAXV (10)
	uint mip;           // M2: MXL (3), fixed level (1, LCM), anisotropic taps log2 (3), K (12, signed 7.4)
	uint mip_base[6];   // M2: the game's levels 1-6: TBP (14), TBW (6); issue 103: cache slot (12, bits 20-31)
	uint pad2[2];
	vec4 hd_rect;       // the texels an HD replacement covers: x, y, width, height (a CLAMP region, else all)
	vec4 light;         // per-pixel lighting: the view-space light direction
	vec4 light_color;
	vec4 ambient;
	vec4 max_color;
	vec4 depth_map;     // issue 142: native_draw.vert
};
layout(std430, set = 0, binding = 4) readonly buffer States { DrawState s[]; } states;
// Issue 131 (GROUND MODERN): a decoded floor draw's material (flag 15 with pad2[1] bit 31: its index in bits 0-23)
struct GroundInfo
{
	vec4 world[3];      // view -> the stage's space (rows of [rotation x scale | translation])
	vec4 mean;          // the material's average colour (0..1) and height
	uint albedo;        // uHd slots: RGB colour, A height
	uint normal;        //            RG the normal's x and y (0.5 flat), B roughness
	float inv_size;     // 1 / the stage's units of one repeat
	float depth;        // the relief's height in the stage's units
	uint flags;         // bit 0: an overlay layer (its own picture; only its edges follow the material's height)
	                    // bit 1: tint set: the colour is the material's own, tinted (no game texels)
	float tint_r, tint_g, tint_b;   // the game picture's average colour (0..1)
	uint under;         // flags bit 3 (issue 137, a border quad): the entry of the material under this one
	                    // flags bit 4 (issue 146, the stage's weight map): albedo is the map (4 textures a layer,
	                    // the layers side by side), under the first of the stage's per-texture entries, pad_a, pad_b
	                    // 1 / the stage's size in x and z, pad_c the number of textures
	float pad_a, pad_b, pad_c;
};
layout(std430, set = 0, binding = 8) readonly buffer Grounds { GroundInfo g[]; } grounds;

layout(push_constant) uniform Registers
{
	vec2 offset;
	vec2 scale;
	uint pass;          // bit 0: blending pass (colour, the blend factor in alpha); bit 1: the part that FAILS the
	                    // alpha test (AFAIL modes), else the part that passes
	uint vram_words;    // words per VRAM copy
	uint reflect;       // issue 116: bit 31 record shiny pixels (flag 26) for the traced reflections, bits 0-23 the frame;
	                    // bit 30 (DW5XL-DEBUG issue 118): the shine-map number view
	uint reflect_width; // the picture's width (the records' row length)
	float sun_gain;     // issue 145 (SUNLIGHT): the sun part's gain (1 GAME: today's picture exactly)
	uint sun;           // bit 31: record each lit pixel's sun share for the traced shadows, bits 0-22 the frame
	uint sun_base;      // where those records start in binding 7 (uvec4s: the picture's pixels; two records each)
	uint pic_flags;     // issue 148: bit 0 the pictures hold linear light (float pictures), bit 1 LIGHTING HDR
	vec4 hdr_sun;       // issue 148 (LIGHTING HDR): the sun part's colour scale (linear)
	vec4 hdr_sky;       // the shade part's (the sky's light) colour scale
} registers;
// issue 116: one record per picture pixel (native_rt.h rt_reflect)
layout(std430, set = 0, binding = 7) writeonly buffer Reflect { uvec4 r[]; } reflectRecords;

vec2 oct_encode(vec3 n)
{
	n /= abs(n.x) + abs(n.y) + abs(n.z);
	vec2 e = n.xy;
	if (n.z < 0.0) e = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
	return e;
}

layout(location = 0) out vec4 FragColor;
#include "native_color.h"

// issue 145: a soft shoulder: colours (0..) at or below 0.7 kept, above it approaching 1 smoothly instead of clipping
vec3 sun_shoulder(vec3 x)
{
	const float k = 0.7;
	return mix(x, k + (1.0 - k) * (1.0 - exp(-(x - k) / (1.0 - k))), greaterThan(x, vec3(k)));
}

#define ST states.s[vState]
bool flag(uint bit) { return (ST.flags & (1u << bit)) != 0u; }
// issue 148: a texel read from a picture (flag 25): back to the PS2's display-encoded colours
vec3 g_overWhite = vec3(1.0);   // issue 148 M3: the picture texel's part above white, in linear light (HDR)
vec4 picture_texel(vec4 v)
{
	if (flag(25) && (registers.pic_flags & 1u) != 0u)
	{
		g_overWhite = max(v.rgb, vec3(1.0));
		v.rgb = srgb_encode(clamp(v.rgb, 0.0, 1.0));
	}
	return v;
}

#include "native_texel.h"

// One texel of mip level `level` (0: TEX0's texture; integer texel coordinates, already wrapped), RGBA 0..255.
// Issue 103 step 3: from the texture cache's decoded image when the draw has one (flag 28: level 0's slot in
// region_u bits 20-31; the smaller levels have 0xfff in mip_base bits 20-31: read from VRAM), else decoded here.
vec4 texel(ivec2 p, uint level)
{
	if (flag(28) && (level == 0u || (ST.mip_base[level - 1u] >> 20u) != 0xfffu))   // (0xfff: that level from VRAM)
	{
		uint slot = level == 0u ? (ST.region_u >> 20u) : (ST.mip_base[level - 1u] >> 20u);
		return roundEven(texelFetch(sampler2D(uHd[nonuniformEXT(slot)], uHdSampler), p, 0) * 255.0);
	}
	uint tbp = ST.tex0 & 0x3fffu, tbw = (ST.tex0 >> 14u) & 63u;
	if (level > 0u)
	{
		tbp = ST.mip_base[level - 1u] & 0x3fffu;
		tbw = max((ST.mip_base[level - 1u] >> 14u) & 63u, 1u);
	}
	uint psm = (ST.tex0 >> 20u) & 63u;
	uint cbp = (ST.tex1 >> 4u) & 0x3fffu, cpsm = (ST.tex1 >> 18u) & 15u;
	bool aem = ((ST.tex1 >> 22u) & 1u) != 0u;
	uint ta0 = ST.texa & 255u, ta1 = (ST.texa >> 8u) & 255u;
	uint c = tx_decode(uint(p.x), uint(p.y), tbp, tbw, psm, cbp, cpsm, ta0, ta1, aem, registers.vram_words * 4u - 1u);
	return vec4(c & 255u, (c >> 8u) & 255u, (c >> 16u) & 255u, c >> 24u);
}

// GS wrap modes on an integer texel coordinate: 0 repeat, 1 clamp, 2 region clamp, 3 region repeat (level: the
// region of a smaller mip level, halved per level).
int wrap(int v, uint mode, int size, uint region, uint level)
{
	int lo = int(region & 1023u) >> level, hi = int((region >> 10u) & 1023u) >> level;
	if (mode == 0u) return v & (size - 1);
	if (mode == 1u) return clamp(v, 0, size - 1);
	if (mode == 2u) return clamp(v, lo, hi);
	return (v & lo) | hi;
}

// One sample of mip level `level` (0: TEX0's texture); t in that level's texels.
vec4 sample_level(vec2 t, uint level)
{
	ivec2 size = max(ivec2(1) << ivec2(int((ST.tex0 >> 26u) & 15u), int(ST.tex1 & 15u)) >> int(level), ivec2(1));
	uint wms = (ST.flags >> 11u) & 3u, wmt = (ST.flags >> 22u) & 3u;
	if (!flag(21) || flag(27))   // (an aligned sprite: the texel under the pixel, see main)
	{
		ivec2 p = ivec2(floor(t));
		return texel(ivec2(wrap(p.x, wms, size.x, ST.region_u, level), wrap(p.y, wmt, size.y, ST.region_v, level)), level);
	}
	vec2 f = t - 0.5;
	ivec2 p = ivec2(floor(f));
	vec2 w = f - vec2(p);
	int x0 = wrap(p.x, wms, size.x, ST.region_u, level), x1 = wrap(p.x + 1, wms, size.x, ST.region_u, level);
	int y0 = wrap(p.y, wmt, size.y, ST.region_v, level), y1 = wrap(p.y + 1, wmt, size.y, ST.region_v, level);
	return mix(mix(texel(ivec2(x0, y0), level), texel(ivec2(x1, y0), level), w.x),
	           mix(texel(ivec2(x0, y1), level), texel(ivec2(x1, y1), level), w.x), w.y);
}

vec4 sample_vram(vec2 t) { return sample_level(t, 0u); }   // t in texels

// M2 (texture filtering): t in level-0 texels, dx/dy its screen-space change per pixel. Up to N bilinear taps along
// the footprint's long axis, at the level where the short side is one texel (as GPUs pick it, not the PS2's 1/Q
// formula), blended between two of the game's levels (trilinear). LCM (fixed level): the game's K picks the level.
vec4 sample_filtered(vec2 t, vec2 dx, vec2 dy)
{
	float lx = length(dx), ly = length(dy);
	float major = max(lx, ly), minor = max(min(lx, ly), 1e-6);
	float maxTaps = float(1u << ((ST.mip >> 4u) & 7u));
	float taps = clamp(ceil(major / minor), 1.0, maxTaps);
	uint mxl = ST.mip & 7u;
	float lod = log2(max(major / taps, 1e-6));
	if ((ST.mip & 8u) != 0u)
		lod = float(int(ST.mip << 13u) >> 20) / 16.0;   // K, signed 7.4
	lod = clamp(lod, 0.0, float(mxl));
	uint l0 = uint(floor(lod)), l1 = min(l0 + 1u, mxl);
	float blend = lod - float(l0);
	vec2 axis = lx >= ly ? dx : dy;
	vec4 a = vec4(0.0), b = vec4(0.0);
	int n = int(taps);
	for (int i = 0; i < n; i++)
	{
		vec2 p = t + axis * ((float(i) + 0.5) / taps - 0.5);
		a += sample_level(p / float(1u << l0), l0);
		if (blend > 0.0 && l1 != l0)
			b += sample_level(p / float(1u << l1), l1);
	}
	a /= taps;
	return (blend > 0.0 && l1 != l0) ? mix(a, b / taps, blend) : a;
}

// Issue 103 M3 (flag 29): the texture cache's image with its mip levels, filtered by the GPU (trilinear, the run's anisotropic
// sampler). Repeat wraps by the sampler; clamp keeps the coordinates inside the outer texel centres. LCM (fixed level):
// the game's K picks the level.
vec4 sample_hardware(vec2 t, vec2 dx, vec2 dy, vec2 size)
{
	uint wms = (ST.flags >> 11u) & 3u, wmt = (ST.flags >> 22u) & 3u;
	if (wms == 1u) t.x = clamp(t.x, 0.5, size.x - 0.5);
	if (wmt == 1u) t.y = clamp(t.y, 0.5, size.y - 0.5);
	vec4 c;
	if ((ST.mip & 8u) != 0u)
		c = textureLod(sampler2D(uHd[nonuniformEXT(ST.region_u >> 20u)], uHdSampler), t / size,
		               clamp(float(int(ST.mip << 13u) >> 20) / 16.0, 0.0, float(ST.mip & 7u)));
	else
		c = textureGrad(sampler2D(uHd[nonuniformEXT(ST.region_u >> 20u)], uHdSampler), t / size, dx / size, dy / size);
	return roundEven(c * 255.0);
}

// Issue 137: a floor material read on one more plane (axis: 0 the stage's zy, 1 xz, 2 xy), for the band where a slope
// lies between two planes: hex tiles as in main(), no relief march. alb: colour and height; bent: the material's
// normal in the stage's space.
void groundPlane(uint gi, int axis, vec3 wp, vec3 wpdx, vec3 wpdy, vec3 N, bool heightOnly, out vec4 alb, out vec3 bent)
{
	#define PLANE2(v) (axis == 1 ? (v).xz : axis == 0 ? (v).zy : (v).xy)
	float invSize = grounds.g[gi].inv_size;
	vec2 uv = PLANE2(wp) * invSize, udx = PLANE2(wpdx) * invSize, udy = PLANE2(wpdy) * invSize;
	vec2 st = uv * 3.4641016;
	vec2 sk = vec2(st.x - 0.57735027 * st.y, 1.15470054 * st.y);
	vec2 b = floor(sk);
	vec3 tw = vec3(fract(sk), 0.0);
	tw.z = 1.0 - tw.x - tw.y;
	vec3 w;
	vec2 corner[3];
	if (tw.z > 0.0) { w = vec3(tw.z, tw.y, tw.x); corner[0] = b; corner[1] = b + vec2(0.0, 1.0); corner[2] = b + vec2(1.0, 0.0); }
	else { w = vec3(-tw.z, 1.0 - tw.y, 1.0 - tw.x); corner[0] = b + vec2(1.0); corner[1] = b + vec2(1.0, 0.0); corner[2] = b + vec2(0.0, 1.0); }
	vec4 ta[3], tn[3];
	vec3 ws;
	vec2 nxy = vec2(0.0);
	mat2 rot[3];
	for (int k = 0; k < 3; k++)
	{
		vec2 c2 = corner[k];
		float a = fract(sin(dot(c2, vec2(127.1, 311.7))) * 43758.5453) * 6.2831853;
		vec2 shift = fract(sin(vec2(dot(c2, vec2(269.5, 183.3)), dot(c2, vec2(419.2, 371.9)))) * 43758.5453);
		rot[k] = mat2(cos(a), sin(a), -sin(a), cos(a));
		if ((grounds.g[gi].flags & 4u) != 0u) { rot[k] = mat2(1.0); shift = vec2(0.0); }
		ta[k] = textureGrad(sampler2D(uHd[nonuniformEXT(grounds.g[gi].albedo)], uShineSampler), rot[k] * uv + shift, rot[k] * udx, rot[k] * udy);
		tn[k] = heightOnly ? vec4(0.5) : textureGrad(sampler2D(uHd[nonuniformEXT(grounds.g[gi].normal)], uShineSampler), rot[k] * uv + shift, rot[k] * udx, rot[k] * udy);
		ws[k] = pow(w[k], 3.0) * (0.25 + ta[k].a);
	}
	ws /= max(ws.x + ws.y + ws.z, 1e-6);
	alb = ta[0] * ws.x + ta[1] * ws.y + ta[2] * ws.z;
	for (int k = 0; k < 3; k++)
		nxy += ws[k] * ((tn[k].rg * 2.0 - 1.0) * rot[k]);
	bent = N;
	float det = dot(wpdx, cross(wpdy, N));
	if (abs(det) > 1e-20)
	{
		vec3 gu = (cross(wpdy, N) * udx.x + cross(N, wpdx) * udy.x) / det;
		vec3 gv = (cross(wpdy, N) * udx.y + cross(N, wpdx) * udy.y) / det;
		if (dot(gu, gu) > 1e-30 && dot(gv, gv) > 1e-30)
			bent = normalize(normalize(gu) * nxy.x + normalize(gv) * nxy.y + N * sqrt(max(1.0 - dot(nxy, nxy), 0.05)));
	}
	#undef PLANE2
}

void main()
{
	// M2: the texture coordinate's change per pixel, taken here in uniform control flow (in texels of level 0)
	vec2 texSize = 1.0 / (ST.texel_scale * 16.0);
	vec2 tq = flag(5) ? vSTQF.xy * (1.0 / 16.0) : vSTQF.xy / vSTQF.z * texSize;
	vec2 tdx = dFdx(tq), tdy = dFdy(tq);
	vec3 pdx = dFdx(vView), pdy = dFdy(vView);   // issue 118: the surface's change per pixel, for the normal map's frame
	// issue 131: the floor materials need the point's position exact across large ground triangles
	vec3 gView = vViewQ.w > 0.0 ? vViewQ.xyz / vViewQ.w : vView;
	vec3 gdx = dFdx(gView), gdy = dFdy(gView);
	// Issue 126 (GROUND DEPTH, flag 15): parallax occlusion mapping on decoded terrain. The height map (128 the surface,
	// 0 depth below it, 255 depth above) is a relief over the flat triangle; the view ray is followed through it from
	// its top to its bottom and every texture read takes the point where it meets the relief. A point under a rise
	// towards the sun, and a slope facing away from it, get less of the light (relief: a factor on the colour, 1 on flat
	// ground). Faded out where the relief's height is less than a pixel wide along the surface (far away).
	float relief = 1.0;
	if (flag(15) && (ST.pad2[1] & 0x80000000u) == 0u && flag(0) && dot(vNormal, vNormal) > 1e-12)
	{
		vec3 r = normalize(vView);   // from the eye to the point
		vec3 N = normalize(vNormal);
		if (dot(N, r) > 0.0) N = -N;   // the side facing the eye
		float det = dot(pdx, cross(pdy, N));
		if (abs(det) > 1e-20)
		{
			// the texture coordinate's gradient along the surface (texels per view unit): dot(gu, pdx) = tdx.x ...
			vec3 gu = (cross(pdy, N) * tdx.x + cross(N, pdx) * tdy.x) / det;
			vec3 gv = (cross(pdy, N) * tdx.y + cross(N, pdx) * tdy.y) / det;
			float rn = min(dot(r, N), -0.12);   // (grazing rays: the shift is limited)
			vec3 rt = r - dot(r, N) * N;
			vec2 perE = vec2(dot(gu, rt), dot(gv, rt)) / rn;   // texture shift per view unit of height
			float depth = float(ST.pad2[1] >> 16u) / 256.0;
			float footprint = max(max(length(tdx), length(tdy)), 1e-6);   // texels per pixel
			// faded out where the relief's height spans less than a pixel along the surface (far away)
			float fade = smoothstep(0.25, 1.0, depth * max(length(gu), length(gv)) / footprint);
			if (fade > 0.0)
			{
				float D = depth * fade;
				vec2 mdx = tdx / ST.hd_rect.zw, mdy = tdy / ST.hd_rect.zw;
				#define ELEVATION(uv) (D * (textureGrad(HEIGHT_MAP, ((uv) - ST.hd_rect.xy) / ST.hd_rect.zw, mdx, mdy).r * 255.0 - 128.0) / 127.0)
				int n = int(mix(32.0, 8.0, clamp(-dot(r, N), 0.0, 1.0)));
				float stepE = 2.0 * D / float(n);
				float ePrev = D, hPrev = ELEVATION(tq + perE * D), eHit = -D;
				for (int i = 1; i <= n; i++)
				{
					float e = D - float(i) * stepE;
					float h = ELEVATION(tq + perE * e);
					if (h >= e)
					{
						float d0 = ePrev - hPrev, d1 = e - h;   // above the relief, then at or under it
						eHit = mix(ePrev, e, d0 / max(d0 - d1, 1e-6));
						break;
					}
					ePrev = e;
					hPrev = h;
				}
				tq += perE * eHit;
				vec3 L = ST.light.xyz;
				if (dot(L, L) > 1e-12)
				{
					L = normalize(L);
					float ln = dot(L, N);
					float shade = 1.0;
					if (ln > 0.02)
					{
						vec3 lt = L - ln * N;
						vec2 perL = vec2(dot(gu, lt), dot(gv, lt)) / ln;   // texture shift per view unit rising towards the sun
						float occ = 0.0;
						for (int k = 1; k <= 8; k++)
						{
							float e = mix(eHit, D, float(k) / 8.0);
							occ = max(occ, (ELEVATION(tq + perL * (e - eHit)) - e) / max(0.25 * D, 1e-3));
						}
						shade = 1.0 - clamp(occ, 0.0, 1.0);
					}
					// the relief's slope bends the normal (central differences one map texel apart)
					vec2 texel = ST.hd_rect.zw / vec2(textureSize(HEIGHT_MAP, 0));
					float dhdu = (ELEVATION(tq + vec2(texel.x, 0.0)) - ELEVATION(tq - vec2(texel.x, 0.0))) / (2.0 * texel.x);
					float dhdv = (ELEVATION(tq + vec2(0.0, texel.y)) - ELEVATION(tq - vec2(0.0, texel.y))) / (2.0 * texel.y);
					vec3 bent = normalize(N - (dhdu * gu + dhdv * gv));
					const float a = 0.45;   // the share of the light that does not come from the sun
					float flatLit = a + (1.0 - a) * max(ln, 0.0);
					float lit = a + (1.0 - a) * max(dot(bent, L), 0.0) * shade;
					relief = clamp(lit / max(flatLit, 1e-3), 0.0, 1.5);
				}
				#undef ELEVATION
			}
		}
	}
	// Issue 131 (GROUND MODERN, flag 15 with pad2[1] bit 31): the floor's material, placed by the point's position in the
	// stage (not the game's texture coordinates): projected along the stage's axis nearest the surface's normal, read as
	// three hex tiles (each turned and shifted by a hash of its corner, blended by weights sharpened with the height:
	// no repeat shows), its height marched as issue 126's relief (in the stage's units), its normal map and the sun's
	// self-shadowing giving the light factor; the colour is the game's texture times the material's detail (the
	// material over its own average), so the stage's colours, paths and patches stay where DW5 painted them.
	bool ground = false;
	// issue 141: a floor draw that mixes another material in (GroundInfo flags bit 3): how much of the other shows
	// here (from the corners' share in the vertex alpha and both heights), and the other's colour detail
	float groundMix = -1.0;                         // >= 0: mixed (the draw's alpha is then opaque)
	vec3 groundDetailOther = vec3(1.0);
	vec3 groundDetail = vec3(1.0);
	float groundHeight = 0.5;
	float groundNear = 0.0;   // 1 where the game's texels are larger than a few pixels: its picture taken blurred
	// Issue 146: the floor from the stage's weight map: the (up to) 4 strongest textures here, strongest first,
	// and the blended colour (x < 0: not such a draw)
	float splatW[4] = float[4](0.0, 0.0, 0.0, 0.0);
	uint splatT[4] = uint[4](0u, 0u, 0u, 0u);
	bool splat = false;
	vec3 splatColor = vec3(-1.0);
	if (flag(15) && (ST.pad2[1] & 0x80000000u) != 0u && dot(vNormal, vNormal) > 1e-12)
	{
		uint gi = ST.pad2[1] & 0xFFFFFFu;
		#define WDIR(v) vec3(dot(grounds.g[gi].world[0].xyz, (v)), dot(grounds.g[gi].world[1].xyz, (v)), dot(grounds.g[gi].world[2].xyz, (v)))
		vec4 vp = vec4(gView, 1.0);
		vec3 wp = vec3(dot(grounds.g[gi].world[0], vp), dot(grounds.g[gi].world[1], vp), dot(grounds.g[gi].world[2], vp));
		vec3 wpdx = WDIR(gdx), wpdy = WDIR(gdy);
		uint splatBase = 0u;
		if ((grounds.g[gi].flags & 16u) != 0u)
		{
			const uint gs = gi;
			const uint count = uint(grounds.g[gs].pad_c), layers = (count + 3u) / 4u;
			#define SPLAT_MAP sampler2D(uHd[nonuniformEXT(grounds.g[gs].albedo)], uShineSampler)
			vec2 msz = vec2(textureSize(SPLAT_MAP, 0));
			vec2 muv = wp.xz * vec2(grounds.g[gs].pad_a, grounds.g[gs].pad_b);
			muv.x = clamp(muv.x, 0.5 * float(layers) / msz.x, 1.0 - 0.5 * float(layers) / msz.x);
			muv.y = clamp(muv.y, 0.5 / msz.y, 1.0 - 0.5 / msz.y);
			for (uint l = 0u; l < layers; l++)
			{
				vec4 w4 = textureLod(SPLAT_MAP, vec2((muv.x + float(l)) / float(layers), muv.y), 0.0);
				for (int ch = 0; ch < 4; ch++)
				{
					float v = w4[ch];
					uint t = l * 4u + uint(ch);
					if (t >= count) v = 0.0;
					for (int k = 0; k < 4; k++)   // kept sorted, strongest first
						if (v > splatW[k])
						{
							float tv = splatW[k]; uint tt = splatT[k];
							splatW[k] = v; splatT[k] = t;
							v = tv; t = tt;
						}
				}
			}
			#undef SPLAT_MAP
			splat = true;
			splatBase = grounds.g[gs].under;
			gi = splatBase + splatT[0];   // the strongest material goes the full way below, the others are added
		}
		vec3 N = normalize(WDIR(vNormal));
		vec3 r = normalize(WDIR(gView));   // from the eye to the point, in the stage's space
		if (dot(N, r) > 0.0) N = -N;
		// Issue 137: the plane the material is laid on follows the surface itself. Where the mesh's normal is more
		// than about 30 degrees off the triangle's own direction (the hills: a fifth of their triangles), the
		// triangle's direction decides; between two planes (a slope more than 30 degrees from both) both are read
		// and blended (axis2, plane2: up to a half each at 45 degrees). Level ground: one plane, as before.
		vec3 Ng = cross(wpdx, wpdy);
		vec3 Np = N;
		if (dot(Ng, Ng) > 1e-30)
		{
			Ng = normalize(Ng);
			if (dot(Ng, r) > 0.0) Ng = -Ng;
			Np = normalize(mix(Ng, N, smoothstep(0.80, 0.92, dot(N, Ng))));
		}
		vec3 an = abs(Np);
		int axis = an.y >= an.x && an.y >= an.z ? 1 : (an.x >= an.z ? 0 : 2);
		int axis2 = axis == 1 ? (an.x >= an.z ? 0 : 2) : axis == 0 ? (an.y >= an.z ? 1 : 2) : (an.y >= an.x ? 1 : 0);
		float plane2 = 0.5 * smoothstep(0.577, 1.0, an[axis2] / max(an[axis], 1e-6));
		#define PLANE(v) (axis == 1 ? (v).xz : axis == 0 ? (v).zy : (v).xy)
		float invSize = grounds.g[gi].inv_size;
		vec2 uv = PLANE(wp) * invSize, udx = PLANE(wpdx) * invSize, udy = PLANE(wpdy) * invSize;
		float det = dot(wpdx, cross(wpdy, N));
		if (abs(det) > 1e-20)
		{
			ground = true;
			// hex tiles (Heitz and Neyret's triangle grid, three corners per point)
			vec2 st = uv * 3.4641016;
			vec2 sk = vec2(st.x - 0.57735027 * st.y, 1.15470054 * st.y);
			vec2 b = floor(sk);
			vec3 tw = vec3(fract(sk), 0.0);
			tw.z = 1.0 - tw.x - tw.y;
			vec3 w;
			vec2 corner[3];
			if (tw.z > 0.0) { w = vec3(tw.z, tw.y, tw.x); corner[0] = b; corner[1] = b + vec2(0.0, 1.0); corner[2] = b + vec2(1.0, 0.0); }
			else { w = vec3(-tw.z, 1.0 - tw.y, 1.0 - tw.x); corner[0] = b + vec2(1.0); corner[1] = b + vec2(1.0, 0.0); corner[2] = b + vec2(0.0, 1.0); }
			mat2 rot[3];
			vec2 shift[3];
			for (int k = 0; k < 3; k++)
			{
				vec2 c2 = corner[k];
				float a = fract(sin(dot(c2, vec2(127.1, 311.7))) * 43758.5453) * 6.2831853;
				shift[k] = fract(sin(vec2(dot(c2, vec2(269.5, 183.3)), dot(c2, vec2(419.2, 371.9)))) * 43758.5453);
				rot[k] = mat2(cos(a), sin(a), -sin(a), cos(a));
				// a pattern (paving, planks; flags bit 2): every tile the same, so the material repeats as it is
				if ((grounds.g[gi].flags & 4u) != 0u) { rot[k] = mat2(1.0); shift[k] = vec2(0.0); }
			}
			#define TILE(slot, k, q) textureGrad(sampler2D(uHd[nonuniformEXT(slot)], uShineSampler), rot[k] * (q) + shift[k], rot[k] * udx, rot[k] * udy)
			const uint albedo = grounds.g[gi].albedo, nslot = grounds.g[gi].normal;
			float meanH = grounds.g[gi].mean.a;
			// the relief: issue 126's march, with the three tiles' height blended by the plain weights
			vec3 gu = (cross(wpdy, N) * udx.x + cross(N, wpdx) * udy.x) / det;   // repeats per stage unit along the surface
			vec3 gv = (cross(wpdy, N) * udx.y + cross(N, wpdx) * udy.y) / det;
			float rn = min(dot(r, N), -0.12);
			vec3 rt = r - dot(r, N) * N;
			vec2 perE = vec2(dot(gu, rt), dot(gv, rt)) / rn;
			float footprint = max(max(length(udx), length(udy)), 1e-9);   // repeats per pixel
			float depth = grounds.g[gi].depth;
			float fade = smoothstep(0.25, 1.0, depth * max(length(gu), length(gv)) / (footprint * 64.0));   // (a 1/64-repeat detail: about a pixel)
			float D = depth * fade;
			#define ELEVATION(q) (D * 2.0 * (w.x * TILE(albedo, 0, q).a + w.y * TILE(albedo, 1, q).a + w.z * TILE(albedo, 2, q).a - meanH))
			vec2 hit = uv;
			if (D > 0.0)
			{
				int n = int(mix(20.0, 6.0, clamp(-dot(r, N), 0.0, 1.0)));
				float stepE = 2.0 * D / float(n);
				float ePrev = D, hPrev = ELEVATION(uv + perE * D), eHit = -D;
				for (int i = 1; i <= n; i++)
				{
					float e = D - float(i) * stepE;
					float h = ELEVATION(uv + perE * e);
					if (h >= e)
					{
						float d0 = ePrev - hPrev, d1 = e - h;
						eHit = mix(ePrev, e, d0 / max(d0 - d1, 1e-6));
						break;
					}
					ePrev = e;
					hPrev = h;
				}
				hit = uv + perE * eHit;
				groundHeight = eHit;
			}
			// colour and normal at the hit, the weights sharpened by each tile's height (higher stones win)
			vec4 ta[3], tn[3];
			vec3 ws;
			for (int k = 0; k < 3; k++)
			{
				ta[k] = TILE(albedo, k, hit);
				tn[k] = TILE(nslot, k, hit);
				ws[k] = pow(w[k], 3.0) * (0.25 + ta[k].a);
			}
			ws /= max(ws.x + ws.y + ws.z, 1e-6);
			vec4 alb = ta[0] * ws.x + ta[1] * ws.y + ta[2] * ws.z;
			groundDetail = alb.rgb / max(grounds.g[gi].mean.rgb, vec3(1.0 / 255.0));
			// the material's normal: each tile's map turned back by its tile's rotation, in the surface's frame
			vec2 nxy = vec2(0.0);
			for (int k = 0; k < 3; k++)
				nxy += ws[k] * ((tn[k].rg * 2.0 - 1.0) * rot[k]);   // (row vector times rot = the inverse turn)
			vec3 T = normalize(gu), B = normalize(gv);
			vec3 bent = normalize(T * nxy.x + B * nxy.y + N * sqrt(max(1.0 - dot(nxy, nxy), 0.05)));
			bent = normalize(mix(N, bent, fade > 0.0 || depth <= 0.0 ? 1.0 : 0.5));   // (no relief at all: the normal map alone shapes the light)
			if (plane2 > 0.0)   // issue 137: the slope's second plane
			{
				vec4 alb2;
				vec3 bent2;
				groundPlane(gi, axis2, wp, wpdx, wpdy, N, false, alb2, bent2);
				alb = mix(alb, alb2, plane2);
				bent = normalize(mix(bent, bent2, plane2));
				groundDetail = alb.rgb / max(grounds.g[gi].mean.rgb, vec3(1.0 / 255.0));
			}
			if (splat)
			{
				// Issue 146: the other materials here, all blended by their weight and height: the highest of
				// weight + 0.35 height shows, the others within 0.2 of it show with it; a material fades out
				// with its weight, so nothing jumps where the 4 strongest change
				vec3 col[4];
				vec3 bn[4];
				float hv[4];
				#define SPLAT_TINT(e) ((grounds.g[e].flags & 2u) != 0u ? vec3(grounds.g[e].tint_r, grounds.g[e].tint_g, grounds.g[e].tint_b) : grounds.g[e].mean.rgb)
				col[0] = SPLAT_TINT(gi) * groundDetail;
				bn[0] = bent;
				hv[0] = alb.a;
				float top = splatW[0] + 0.35 * hv[0];
				for (int k = 1; k < 4; k++)
				{
					col[k] = vec3(0.0); bn[k] = bent; hv[k] = 0.0;
					if (splatW[k] < 1.0 / 255.0) continue;
					const uint go = splatBase + splatT[k];
					vec4 albK;
					vec3 bentK;
					groundPlane(go, axis, wp, wpdx, wpdy, N, false, albK, bentK);
					col[k] = SPLAT_TINT(go) * albK.rgb / max(grounds.g[go].mean.rgb, vec3(1.0 / 255.0));
					bn[k] = bentK;
					hv[k] = albK.a;
					top = max(top, splatW[k] + 0.35 * hv[k]);
				}
				#undef SPLAT_TINT
				vec3 sumC = vec3(0.0), sumN = vec3(0.0);
				float sumB = 0.0;
				for (int k = 0; k < 4; k++)
				{
					float bk = max(splatW[k] + 0.35 * hv[k] - top + 0.2, 0.0) * smoothstep(0.0, 0.08, splatW[k]);
					sumC += bk * col[k];
					sumN += bk * bn[k];
					sumB += bk;
				}
				splatColor = sumC / max(sumB, 1e-6);
				bent = normalize(sumN);
			}
			else if ((grounds.g[gi].flags & 8u) != 0u)   // issue 141: the other material, where the higher of the two shows first
			{
				const uint go = grounds.g[gi].under;
				vec4 albU;
				vec3 bentU;
				groundPlane(go, axis, wp, wpdx, wpdy, N, false, albU, bentU);
				float share = clamp(vColor.a * 255.0 / 128.0, 0.0, 1.0);   // 0 .. 0.5 over this cell, 0.5 .. 1 over the neighbour
				groundMix = smoothstep(0.25, 0.75, share + 0.35 * (albU.a - alb.a));
				groundDetailOther = albU.rgb / max(grounds.g[go].mean.rgb, vec3(1.0 / 255.0));
				bent = normalize(mix(bent, bentU, groundMix));
			}
			vec3 L = ST.light.xyz;
			if (dot(L, L) > 1e-12)
			{
				L = normalize(WDIR(L));
				float ln = dot(L, N);
				float shade = 1.0;
				if (ln > 0.02 && D > 0.0)
				{
					vec3 lt = L - ln * N;
					vec2 perL = vec2(dot(gu, lt), dot(gv, lt)) / ln;
					float occ = 0.0;
					for (int k = 1; k <= 6; k++)
					{
						float e = mix(groundHeight, D, float(k) / 6.0);
						occ = max(occ, (ELEVATION(hit + perL * (e - groundHeight)) - e) / max(0.25 * D, 1e-3));
					}
					shade = 1.0 - clamp(occ, 0.0, 1.0);
				}
				const float a = 0.45;   // the share of the light that does not come from the sun
				float flatLit = a + (1.0 - a) * max(ln, 0.0);
				float lit = a + (1.0 - a) * max(dot(bent, L), 0.0) * shade;
				relief = clamp(lit / max(flatLit, 1e-3), 0.0, 1.25);
			}
			// the game's texels on screen: up close (texels over 3 pixels) its picture is taken blurred
			float gameFoot = max(max(length(tdx), length(tdy)), 1e-6);   // game texels per pixel
			groundNear = 1.0 - smoothstep(0.35, 0.6, gameFoot);
			#undef ELEVATION
			#undef TILE
		}
		#undef PLANE
		#undef WDIR
	}
	// Issue 101 (sharper 2D, flag 27): a sprite whose texels map 1:1 onto PS2 pixels. The GS reads texel floor(u(i))
	// for PS2 pixel i (u taken at the pixel's corner); here texel floor(u(i)) lies exactly over PS2 pixel i, and each
	// high-resolution pixel reads the point of it under its own centre c: t = c + floor(u - x), u - x being the same
	// for every pixel of the sprite. A high-resolution picture read 1:1 is copied exactly (no half-pixel shift), a
	// texel stays one crisp block, and at PS2 resolution (c = i + 0.5) it is the GS's texel. (k = 0.5 / offset.)
	vec2 aligned = vec2(0.0);
	if (flag(27))
	{
		vec2 c = gl_FragCoord.xy * (2.0 * registers.offset);   // the pixel's centre, in PS2 pixels
		vec2 q = c - registers.offset;                         // where the coordinates were taken (see native_draw.vert)
		aligned = c + floor(roundEven((tq - q) * 16.0) * (1.0 / 16.0));
	}
	vec4 cv = vColor * 255.0;
	float sunShare = -1.0;    // issue 145: the sun's share of a lit pixel's light (-1: not a lit draw)
	vec3 hdrShade = vec3(-1.0);   // issue 148: the lit colour's shade part over the whole (per channel, PS2 units)
	bool hdrDone = false;
	vec3 specN = vec3(0.0);   // specular highlights (flag 26): the unit normal and the lit share (N.L, 0 in shadow)
	float specLit = 0.0;
	// Issue 118 (SPECULAR PBR, flag 30; flag 31: the map is a .pbr map: roughness, metalness, normal x, y)
	const bool pbrShade = flag(26) && flag(30);
	const bool pbrMap = pbrShade && flag(31);
	vec4 pbrTexel = vec4(0.0);
	if (pbrShade)
		pbrTexel = textureGrad(SHINE_MAP, (tq - ST.hd_rect.xy) / ST.hd_rect.zw, tdx / ST.hd_rect.zw, tdy / ST.hd_rect.zw);
	if (flag(16))
	{
		// Phase 2: the character program's lighting, min(vf12 * max(N.L, 0) + vf15, vf29), at every pixel instead of
		// at the corners (N: the interpolated normal at the corners' length, as the game's weighted normals).
		float len = length(vNormal);
		vec3 n = len > 1e-6 ? vNormal * (vNormalLength / len) : vec3(0.0);
		if (pbrMap && len > 1e-6)
		{
			// issue 118: the normal map bends the normal; its frame (texture u, v in view space) from the derivatives
			// of the surface and of the texture coordinates (cotangent frame: no tangents needed from the mesh)
			vec3 N = vNormal / len;
			vec3 dp2perp = cross(pdy, N), dp1perp = cross(N, pdx);
			vec3 T = dp2perp * tdx.x + dp1perp * tdy.x;
			vec3 B = dp2perp * tdx.y + dp1perp * tdy.y;
			vec2 nxy = clamp((pbrTexel.ba * 255.0 - 128.0) / 127.0, -1.0, 1.0);
			if (dot(T, T) > 1e-20 && dot(B, B) > 1e-20)
			{
				// each axis made unit on its own: a stretched mapping keeps the map's tilt on both axes
				vec3 bent = normalize(normalize(T) * nxy.x + normalize(B) * nxy.y + N * sqrt(max(1.0 - dot(nxy, nxy), 0.05)));
				n = bent * vNormalLength;
			}
		}
		float nl = max(dot(n, ST.light.xyz), 0.0);
		if (flag(17) && !flag(19))
			nl *= shadow_lit();   // in a shadow: the program's ambient light only
		{
			// issue 145: the sun's share of this pixel's light (luminance of light colour x N.L against the whole)
			const vec3 lw = vec3(0.3, 0.59, 0.11);
			const float sunL = dot(ST.light_color.rgb * nl, lw), allL = sunL + dot(ST.ambient.rgb, lw);
			sunShare = allL > 1e-4 ? clamp(sunL / allL, 0.0, 1.0) : 0.0;
		}
		if (flag(26) && len > 1e-6)
		{
			specN = pbrMap ? normalize(n) : vNormal / len;
			specLit = min(nl, 1.0);
		}
		if ((registers.pic_flags & 2u) != 0u)   // issue 148: the same formula without the sun (N.L 0)
			hdrShade = flag(18) ? min(floor(cv.rgb * ST.ambient.rgb), ST.max_color.rgb)
			                    : floor(min(ST.ambient.rgb, ST.max_color.rgb) + 0.5);
		if (flag(18))   // phase 3, world programs: min(floor(colour * (ambient + light colour * N.L)), 255)
			cv.rgb = min(floor(cv.rgb * (ST.ambient.rgb + ST.light_color.rgb * nl)), ST.max_color.rgb);
		else
			cv.rgb = floor(min(ST.light_color.rgb * nl + ST.ambient.rgb, ST.max_color.rgb) + 0.5);
		if (hdrShade.x >= 0.0)
			hdrShade = clamp(hdrShade / max(cv.rgb, vec3(1e-3)), 0.0, 1.0);
	}
	vec4 c = cv;
	vec4 shineMap = vec4(0.0);   // issue 116: the shine map's value and the texel, for the reflection record
	vec3 shineTexel = vec3(0.0);
	if (flag(0))
	{
		// As paraLLEl-GS's ubershader (sample_texture): coordinates in the PS2 texture's texels, clamped to the
		// texel centres, snapped to 1/16 texel; an HD replacement is sampled at the same place.
		vec2 size = 1.0 / (ST.texel_scale * 16.0);
		vec2 t = tq;   // (as computed above; issue 126: the point the relief puts there)
		if (flag(27))
			t = aligned;
		const float inside = 1.0 / 1024.0;   // aligned sprites: clamps keep t inside the edge texels, at their edges
		vec4 ct;
		if (flag(24))
		{
			// M2: filtered (mip levels, anisotropic), from the unsnapped coordinates and their screen-space change
			if (flag(20))
				ct = roundEven(picture_texel(textureGrad(HD_TEXTURE, (t - ST.hd_rect.xy) / ST.hd_rect.zw, tdx / ST.hd_rect.zw, tdy / ST.hd_rect.zw)) * 255.0);
			else if (flag(29))
				ct = sample_hardware(t, tdx, tdy, size);
			else
				ct = roundEven(sample_filtered(t, tdx, tdy));
		}
		else if (flag(20))
		{
			// an HD replacement, sampled where the PS2 texture would be (clamped to the texel centres)
			// (a region-clamped draw's replacement covers its region only: clamped to the region's texel centres)
			uint wms = (ST.flags >> 11u) & 3u, wmt = (ST.flags >> 22u) & 3u;
			if (flag(25) && flag(27))
			{
				// an aligned sprite on a picture: the GS's clamps at the edge texels' outer edges
				if (wms == 1u) t.x = clamp(t.x, 0.0, size.x - inside);
				else if (wms == 2u) t.x = clamp(t.x, float(ST.region_u & 1023u), float((ST.region_u >> 10u) & 1023u) + 1.0 - inside);
				if (wmt == 1u) t.y = clamp(t.y, 0.0, size.y - inside);
				else if (wmt == 2u) t.y = clamp(t.y, float(ST.region_v & 1023u), float((ST.region_v >> 10u) & 1023u) + 1.0 - inside);
			}
			else if (flag(25))
			{
				// M1: a high-resolution picture of a frame buffer: the GS's own clamps (whole texture, or region)
				if (wms == 1u) t.x = clamp(t.x, 0.5, size.x - 0.5);
				else if (wms == 2u) t.x = clamp(t.x, float(ST.region_u & 1023u) + 0.5, float((ST.region_u >> 10u) & 1023u) + 0.5);
				if (wmt == 1u) t.y = clamp(t.y, 0.5, size.y - 0.5);
				else if (wmt == 2u) t.y = clamp(t.y, float(ST.region_v & 1023u) + 0.5, float((ST.region_v >> 10u) & 1023u) + 0.5);
			}
			else
			{
				float edge = flag(27) ? 0.0 : 0.5;   // aligned: to the edge texels' outer edges
				if (wms == 1u || wms == 2u) t.x = clamp(t.x, ST.hd_rect.x + edge, ST.hd_rect.x + ST.hd_rect.z - max(edge, inside));
				if (wmt == 1u || wmt == 2u) t.y = clamp(t.y, ST.hd_rect.y + edge, ST.hd_rect.y + ST.hd_rect.w - max(edge, inside));
			}
			if (!flag(27))
				t = (floor(t * 16.0 + 1.0 / 64.0) + 16.0 / 1024.0) * 0.0625;
			ct = roundEven(picture_texel(textureLod(HD_TEXTURE, (t - ST.hd_rect.xy) / ST.hd_rect.zw, 0.0)) * 255.0);
		}
		else
		{
			if (!flag(27))
				t = (floor(t * 16.0 + 1.0 / 64.0) + 16.0 / 1024.0) * 0.0625;   // snapped to 1/16 texel as the GS
			ct = roundEven(sample_vram(t));
		}
		if (ground)
		{
			// issue 131: the game's picture (blurred up close) times the material's detail; an overlay layer keeps its
			// picture, its alpha follows the material's height (lower first)
			const bool layer = (grounds.g[ST.pad2[1] & 0xFFFFFFu].flags & 1u) != 0u;
			if (splatColor.x >= 0.0)   // issue 146: the materials' own colours, tinted and blended by the weight map
				ct.rgb = min(splatColor * 255.0, 255.0);
			else if ((grounds.g[ST.pad2[1] & 0xFFFFFFu].flags & 2u) != 0u)
			{
				// owner 2026-12-17: the material's own colour at its own resolution, brought to the average colour of
				// the game picture it stands for; none of the game's texels (their repeat and size showed through)
				const uint gt = ST.pad2[1] & 0xFFFFFFu;
				ct.rgb = min(vec3(grounds.g[gt].tint_r, grounds.g[gt].tint_g, grounds.g[gt].tint_b) * 255.0 * groundDetail, 255.0);
				if (groundMix >= 0.0)   // issue 141: the other material in its own tint (its own colour if it has none)
				{
					const uint go = grounds.g[gt].under;
					vec3 tintO = (grounds.g[go].flags & 2u) != 0u ? vec3(grounds.g[go].tint_r, grounds.g[go].tint_g, grounds.g[go].tint_b)
					                                             : grounds.g[go].mean.rgb;
					ct.rgb = mix(ct.rgb, min(tintO * 255.0 * groundDetailOther, 255.0), groundMix);
				}
			}
			else if (layer)
				ct.a = clamp(ct.a + (groundHeight < 0.0 ? 24.0 : -24.0) * min(abs(groundHeight) / max(grounds.g[ST.pad2[1] & 0xFFFFFFu].depth, 1e-3), 1.0), 0.0, 255.0);
			else
			{
				vec4 low = ct;
				if (groundNear > 0.0 && flag(20))
					low = textureGrad(HD_TEXTURE, (tq - ST.hd_rect.xy) / ST.hd_rect.zw, tdx * 8.0 / ST.hd_rect.zw, tdy * 8.0 / ST.hd_rect.zw) * 255.0;
				ct.rgb = min(mix(ct.rgb, low.rgb, groundNear) * (groundMix >= 0.0 ? mix(groundDetail, groundDetailOther, groundMix) : groundDetail), 255.0);
			}
		}
		ct = clamp(ct, 0.0, 255.0);   // issue 148: a float picture read as a texture can hold more than white or less than black
		uint tfx = (ST.flags >> 1u) & 3u;
		bool tcc = flag(3);
		if (tfx == 0u)
		{
			c.rgb = min(cv.rgb * ct.rgb / 128.0, 255.0);
			c.a = tcc ? min(cv.a * ct.a / 128.0, 255.0) : cv.a;
		}
		else if (tfx == 1u)
		{
			c.rgb = ct.rgb;
			c.a = tcc ? ct.a : cv.a;
		}
		else
		{
			c.rgb = min(cv.rgb * ct.rgb / 128.0 + cv.a, 255.0);
			c.a = tcc ? (tfx == 2u ? min(ct.a + cv.a, 255.0) : ct.a) : cv.a;
		}
		if (groundMix >= 0.0) c.a = 128.0;   // issue 141: the vertex alpha was the share, the draw is opaque
		if (flag(26))
		{
			// Blinn-Phong from the program's light: map red = how shiny, alpha = how sharp (exponent 8..32); the
			// highlight takes the light's and the texel's colour (metal reflects its own colour), at most the
			// strength's share of full brightness. A map value of 0 adds exactly nothing.
			const float strength = float(ST.pad2[1] >> 16u) / 65535.0;
			if (pbrShade)
			{
				// Issue 118: PBR. Roughness and metalness from the .pbr map, else from the shine map (sharp -> smooth,
				// shiny -> metal). GGX highlight with Smith shadowing and Schlick's Fresnel; metal reflects its own
				// colour and keeps less of the diffuse light. Scaled so the default strength (0.35) is 1.
				vec4 m = pbrMap ? pbrTexel : textureGrad(SHINE_MAP, (tq - ST.hd_rect.xy) / ST.hd_rect.zw, tdx / ST.hd_rect.zw, tdy / ST.hd_rect.zw);
				float rough = clamp(pbrMap ? m.r : mix(0.9, 0.3, m.a), 0.08, 1.0);
				float metal = pbrMap ? m.g : smoothstep(0.45, 0.8, m.r);
				vec3 albedo = clamp(ct.rgb / 128.0, 0.0, 1.0);
				vec3 L = normalize(ST.light.xyz), V = -normalize(vView), H = normalize(L + V);
				float nv = max(dot(specN, V), 1e-3), nh = max(dot(specN, H), 0.0), vh = max(dot(V, H), 0.0);
				float a = rough * rough, a2 = a * a;
				float d = nh * nh * (a2 - 1.0) + 1.0;
				float D = a2 / (3.14159265 * d * d);
				float kg = (rough + 1.0) * (rough + 1.0) / 8.0;
				float G = 1.0 / ((nv * (1.0 - kg) + kg) * (specLit * (1.0 - kg) + kg));   // G / (NV NL), NL = specLit
				vec3 F0 = mix(vec3(0.04), albedo, metal);
				// owner 2026-12-16 (issue 120, faint sheen): rough non-metals (cloth, fur: roughness 0.8 and up) flared
				// like metal at glancing angles (plain Schlick reaches 1 there). For them the grazing Fresnel is capped
				// at max(1 - roughness, F0) (Lagarde's roughness-aware Schlick) and the highlight kept at a quarter;
				// roughness 0.6 and below (leather, skin, hair, lacquer) and metal are unchanged.
				const float sheen = smoothstep(0.6, 0.8, rough) * (1.0 - metal);
				vec3 Fmax = mix(vec3(1.0), max(vec3(1.0 - rough), F0), sheen);
				vec3 F = F0 + (Fmax - F0) * pow(1.0 - vh, 5.0);
				vec3 spec = D * G * F * 0.25 * specLit * 3.14159265 * (strength / 0.35) * mix(1.0, 0.25, sheen);
				c.rgb *= 1.0 - 0.08 * metal;   // metal keeps most of the game's diffuse light (its look wins: spec 118)
				c.rgb = min(c.rgb + spec * 255.0 * (ST.light_color.rgb / 128.0), 255.0);
				shineMap = vec4(mix(0.25, 1.0, metal) * (1.0 - rough), 0.0, 0.0, 1.0 - rough);   // for the reflections
				shineTexel = mix(vec3(255.0), ct.rgb, metal);   // a non-metal's reflection is not tinted
			}
			else
			{
				vec4 m = textureGrad(SHINE_MAP, (tq - ST.hd_rect.xy) / ST.hd_rect.zw, tdx / ST.hd_rect.zw, tdy / ST.hd_rect.zw);
				float e = 8.0 * exp2(2.0 * m.a);
				vec3 h = normalize(normalize(ST.light.xyz) - normalize(vView));
				float k = strength * m.r * pow(max(dot(specN, h), 0.0), e) * specLit;
				shineMap = m;
				shineTexel = ct.rgb;
				c.rgb = min(c.rgb + k * 255.0 * (ST.light_color.rgb / 128.0) * (ct.rgb / 128.0), 255.0);
			}
		}
	}
	if (flag(15))
		c.rgb = min(c.rgb * relief, 255.0);   // issue 126: the relief's light and shade
	// issue 148 (LIGHTING HDR): the lit colour split in linear light into its shade part (the game's ambient: the
	// sky's light, tinted) and its sun part (strong, its shadow taken from it alone); kept above white
	if (hdrShade.x >= 0.0)
	{
		const vec3 whole = srgb_decode(c.rgb / 255.0), shadePart = srgb_decode(c.rgb * hdrShade / 255.0);
		const float sh = flag(17) && flag(19) ? shadow_lit() : 1.0;
		const vec3 sun = max(whole - shadePart, vec3(0.0)) * registers.hdr_sun.rgb * sh;
		const vec3 sky = shadePart * registers.hdr_sky.rgb;
		const vec3 lw = vec3(0.2126, 0.7152, 0.0722);
		sunShare = clamp(dot(sun, lw) / max(dot(sun + sky, lw), 1e-6), 0.0, 1.0);
		c.rgb = srgb_encode(sun + sky) * 255.0;
		hdrDone = true;
	}
	// issue 145 (SUNLIGHT STRONG / VERY STRONG): the sun part times the gain, a soft shoulder (never darker than GAME);
	// the share from here on is the gained one
	if (!hdrDone && registers.sun_gain > 1.0 && sunShare > 0.0)
	{
		const vec3 x0 = c.rgb / 255.0;
		const vec3 x = x0 * (1.0 + (registers.sun_gain - 1.0) * sunShare);
		c.rgb = 255.0 * max(sun_shoulder(x), min(x0, vec3(1.0)));
		sunShare = sunShare * registers.sun_gain / (sunShare * registers.sun_gain + 1.0 - sunShare);
	}
	if (flag(17) && (!flag(16) || flag(19)) && !hdrDone)
	{
		if (registers.sun_gain > 1.0 && sunShare >= 0.0)   // issue 145: the shadow takes the sun part only (floor 25 %)
			c.rgb *= max(1.0 - sunShare * (1.0 - shadow_lit()), 0.25);
		else
			c.rgb *= mix(shadow.params.x, 1.0, shadow_lit());   // corner colours, and the world (19): darkened as the ground is
	}
	c = floor(c);   // the GS works in whole 8-bit steps

	if (flag(4))
	{
		float f = floor(vSTQF.w * 255.0 + 0.5);
		vec3 fog = vec3(unpackUnorm4x8(ST.fog_color).rgb) * 255.0;
		c.rgb = floor(fog + (c.rgb - fog) * f * (1.0 / 256.0) + 0.5);
	}

	if (flag(6))
	{
		uint a = uint(c.a), ref = ST.alpha_ref;
		bool pass;
		switch ((ST.flags >> 7u) & 7u)
		{
		case 0u: pass = false; break;
		case 1u: pass = true; break;
		case 2u: pass = a < ref; break;
		case 3u: pass = a <= ref; break;
		case 4u: pass = a == ref; break;
		case 5u: pass = a >= ref; break;
		case 6u: pass = a > ref; break;
		default: pass = a != ref; break;
		}
		if (pass == ((registers.pass & 2u) != 0u))
			discard;   // each pass draws its part: what passes the test, or (AFAIL modes) what fails it
	}
	else if ((registers.pass & 2u) != 0u)
		discard;

	// issue 116: a shiny pixel (shine map, a normal) that is drawn: recorded for the traced reflections (a pixel
	// drawn over later, or hidden by the depth test, is told apart there by its depth)
	if ((registers.reflect & 0x80000000u) != 0u && flag(26) && (registers.pass & 2u) == 0u && shineMap.r > 0.0 &&
	    dot(specN, specN) > 0.5)
	{
		const uint i = uint(gl_FragCoord.y) * registers.reflect_width + uint(gl_FragCoord.x);
		reflectRecords.r[i] = uvec4(packSnorm2x16(oct_encode(specN)), floatBitsToUint(vView.z),
		                            packUnorm4x8(vec4(shineTexel / 255.0, clamp(shineMap.r, 0.0, 1.0))),
		                            0x80000000u | (uint(clamp(shineMap.a, 0.0, 1.0) * 127.0) << 24u) | (pbrMap ? 0x800000u : 0u) |
		                            (registers.reflect & 0x7FFFFFu));   // issue 118: bit 23 a .pbr map, 23 bits of frame
	}

	// issue 145: a lit pixel drawn (not blended): its sun share and depth, for the traced shadows (native_rt.comp
	// sun_record; a pixel drawn over later is told apart there by its depth)
	if ((registers.sun & 0x80000000u) != 0u && sunShare >= 0.0 && registers.pass == 0u)
	{
		const uint i = uint(gl_FragCoord.y) * registers.reflect_width + uint(gl_FragCoord.x);
		const uvec2 v = uvec2(floatBitsToUint(vView.z), 0x80000000u | ((registers.sun & 0x7FFFFFu) << 8u) | uint(sunShare * 255.0 + 0.5));
		if ((i & 1u) == 0u) reflectRecords.r[registers.sun_base + (i >> 1u)].xy = v;
		else reflectRecords.r[registers.sun_base + (i >> 1u)].zw = v;
	}

	float stored_alpha = flag(10) ? float(uint(c.a) | 0x80u) : c.a;
	if ((registers.pass & 1u) != 0u)
	{
		// blending pass: the colour, and the blend factor in alpha (alpha written by the second pass)
		float factor = ((ST.flags >> 13u) & 3u) == 2u ? ST.fix : c.a / 128.0;
		FragColor = vec4(c.rgb / 255.0, min(factor, 1.0));
	}
	else
		FragColor = vec4(c.rgb, stored_alpha) / 255.0;
	if ((registers.pic_flags & 1u) != 0u)   // issue 148: linear light in the picture (blended there in linear light)
		FragColor.rgb = srgb_decode(FragColor.rgb) * g_overWhite;   // issue 148 M3: a picture above white (HDR) keeps that part
	// DW5XL-DEBUG issue 118 (PS2X_SHINE_ID_VIEW): a shine-mapped draw paints its map's number (pad2[1] high half) and
	// a marker (blue 171) instead, opaque; tests measure each texture's pixels
	if ((registers.reflect & 0x40000000u) != 0u && flag(26))
	{
		const uint id = ST.pad2[1] >> 16u;
		FragColor = vec4(float(id & 255u), float((id >> 8u) & 255u), 171.0, 255.0) / 255.0;
	}
}
