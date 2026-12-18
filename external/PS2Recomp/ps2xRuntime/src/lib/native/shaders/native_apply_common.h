// DW5XL fork, issue 101 (phase 2 effects; A1 2026-12-14: on the high-resolution picture): shared by the passes over
// what has been drawn so far this frame (native_shadow_apply.comp, native_ao.comp, native_gi.comp). They work on the
// frame buffer's picture (colour, a storage image) and its depth (Z / 2^32, sampled), at the picture's resolution:
// hires pixel X stands for the GS position X / k (as the draws map it).
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform image2D uColor;   // (issue 148: RGBA8 or RGBA16F)
// Issue 148: 1 = the picture holds linear light (float pictures): the passes read and write it display-encoded as
// before (set by the renderer; 0 for RGBA8 pictures)
layout(constant_id = 0) const uint kLinearPicture = 0u;
#include "native_color.h"
vec4 picture_load(ivec2 p)
{
	vec4 v = imageLoad(uColor, p);
	if (kLinearPicture != 0u) v.rgb = srgb_encode(v.rgb);
	return v;
}
// issue 148 M3: light added to the picture stops at white, except under LIGHTING HDR (bit 1: the tonemap follows)
vec3 picture_cap(vec3 v) { return (kLinearPicture & 2u) != 0u ? max(v, vec3(0.0)) : min(v, vec3(1.0)); }
void picture_store(ivec2 p, vec4 v)
{
	if (kLinearPicture != 0u) v.rgb = srgb_decode(v.rgb);
	imageStore(uColor, p, v);
}
layout(set = 0, binding = 1) uniform sampler2D uDepth;
#define SHADOW_CMP_BINDING 6
#include "native_shadow_cascades.h"   // issue 106: the shadow block (binding 2) and SHADOW QUALITY's cascades
layout(set = 0, binding = 3) uniform sampler2D uShadow;
layout(std430, set = 0, binding = 4) buffer Scratch { uint data[]; } scratch;   // native_gi.comp: the gathered light

layout(push_constant) uniform Registers
{
	uvec2 size;                         // the picture's pixels
	float kx, ky;                       // picture pixels per GS pixel
	float ofx, ofy;                     // XYOFFSET in pixels (as the draws used it)
	float fx, fy, cx, cy, za, zb;       // the game camera (pixel = fx * x / z + cx - ofx; Z = za + zb / z)
	float ao_radius, ao_strength;       // native_ao.comp
	float gi_radius, gi_strength;       // native_gi.comp
	uint gi_step;                       // 0: gather the bounce light into the scratch buffer, 1: add it
	uint view;                          // DW5XL-DEBUG issue 105: the debug view (0 off; 1 ao, 2 gi, 3 depth, 4 normal)
	uint view_step;                     // native_ao.comp in a view: 0 measure (counters only), 1 write the view
	uint ao_step;                       // issue 113: native_ao.comp 0 the factor into the scratch buffer, 1 smooth + apply
	uint light_count, light_flags;      // issue 112: native_lights.comp: lights in the scratch buffer; 1 light, 2 flames, 4 shadows
	float time, light_strength;         // issue 112: the flames' clock (seconds), unused
#ifdef EXTRA_REGISTERS
	EXTRA_REGISTERS                     // issue 116: the ray-traced passes' own (native_rt.h)
#endif
} registers;

// DW5XL-DEBUG issue 105 (A1, PS2X_EFFECT_VIEW): counters of the debug view, filled while a view is on (never read or
// written otherwise); the renderer prints them ([effect:view]). Indices as in gs_native_renderer.cpp (ViewStat).
layout(std430, set = 0, binding = 5) buffer ViewStats { uint v[]; } stats;
const uint kDepthMin = 0u, kDepthMax = 1u, kZMin = 2u, kZMax = 3u, kPixels = 4u, kWithDepth = 5u;
const uint kEqualX = 6u, kPairsX = 7u, kEqualY = 8u, kPairsY = 9u, kDegenerate = 10u;
const uint kNormalY = 11u, kNormalX = 12u, kNormalZ = 13u;
const uint kAoSamples = 14u, kAoNoDepth = 15u, kAoOccluded = 16u, kAoPixels = 17u, kAoSum = 18u, kAoBins = 19u;   // 16 bins
const uint kGiSamples = 35u, kGiHits = 36u, kGiInRange = 37u, kGiFacing = 38u, kGiPixels = 39u, kGiVisible = 40u;
const uint kGiMax = 41u, kGiSum = 42u, kGiBins = 43u;   // 16 bins
const uint kGiChanged = 59u, kAoChanged = 60u;          // pixels whose 8-bit colour the pass would change
const uint kViewStats = 64u;
// would the 8-bit picture change from c to e?
bool changes8(vec3 c, vec3 e) { return any(notEqual(uvec3(c * 255.0 + 0.5), uvec3(clamp(e, 0.0, 1.0) * 255.0 + 0.5))); }
const float kBounceViewScale = 16.0;    // the gi view shows the gathered bounce times this
// log2 bins of an amount: bin k holds [2^k, 2^(k+1)) / 512 (bin 0 also everything below 2/512; 1/255 falls in bin 1)
uint log_bin(float a) { return uint(clamp(floor(log2(max(a, 1e-9) * 512.0)), 0.0, 15.0)); }
vec4 view_marker(bool hasDepth) { return hasDepth ? vec4(0.3, 0.0, 0.0, 1.0) : vec4(0.0, 0.0, 0.25, 1.0); }   // red: no normal; blue: no depth

vec2 gs_position(ivec2 X) { return vec2(X) / vec2(registers.kx, registers.ky); }
ivec2 picture_pixel(vec2 gs) { return ivec2(floor(gs * vec2(registers.kx, registers.ky) + 0.5)); }
ivec2 clamp_pixel(ivec2 X) { return clamp(X, ivec2(0), ivec2(registers.size) - 1); }
// GS Z at a picture pixel (0: nothing drawn)
float gs_z(ivec2 X) { return texelFetch(uDepth, clamp_pixel(X), 0).r * 4294967296.0; }

// the view-space position of a GS position with GS Z
vec3 view_position(vec2 pixel, float depth)
{
	return vec3((pixel.x + registers.ofx - registers.cx) * depth / registers.fx,
	            (pixel.y + registers.ofy - registers.cy) * depth / registers.fy, depth);
}
float view_depth(float z) { float fz = z - registers.za; return z < 0.5 || fz <= 0.0 ? 0.0 : registers.zb / fz; }
