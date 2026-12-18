// DW5XL fork, issue 116 (2026-12-16): ray tracing for the effect passes. The renderer builds one scene a frame from the
// triangles of the frame's decoded meshes (characters, weapons; with WORLD on the ground, buildings, trees and fences),
// in the game camera's view space, as they were drawn; rays start from the finished picture's pixels (position from
// the depth, as native_apply_common.h) and are traced with ray queries.
// Cut-out triangles (leaves, grass, fence slats, alpha-tested parts) keep the texels their own draw shows: a hit is
// confirmed only where the texel passes the draw's alpha test (as native_shadow.frag), else the ray goes on.
// Include after defining nothing; it brings native_apply_common.h with the registers below.
#extension GL_EXT_ray_query : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
#define EXTRA_REGISTERS \
	vec4 rt_light;  /* xyz: towards the sun (view space, unit), w: the sun's angular radius (tan) */ \
	uvec4 rt_info;  /* x: VRAM words, y: frame number (noise), z: rays per pixel, w: the pass (kRt...) */
#include "native_apply_common.h"
#include "data_structures.h"
#include "swizzle_utils.h"

layout(set = 0, binding = 7) uniform accelerationStructureEXT uScene;
layout(std430, set = 0, binding = 8) readonly buffer RtVerts { vec4 v[]; } rt_verts;     // xyz view, w: cut-out rule
layout(std430, set = 0, binding = 9) readonly buffer RtTexels { vec2 t[]; } rt_texels;   // texel coordinates
struct CasterState   // NativeRenderer::CasterState (native_shadow.frag)
{
	uint tex0, tex1, texa, region_u, region_v, rule, pad0, pad1;
};
layout(std430, set = 0, binding = 10) readonly buffer RtStates { CasterState s[]; } rt_states;
layout(std430, set = 0, binding = 11) readonly buffer VRAM { uint data[]; } vram;
// the shiny pixels the draws recorded (native_draw.frag, flag 26), one per picture pixel: x the view-space normal
// (octahedral, snorm 2x16), y its view depth (float), z tint rgb and reflectivity (unorm 4x8), w bit 31 recorded,
// bits 24-30 sharpness, 0-23 the frame number
layout(std430, set = 0, binding = 12) readonly buffer RtReflect { uvec4 r[]; } rt_reflect;
#include "native_texel.h"

// the passes (rt_info.w)
const uint kRtShadowTrace = 0u, kRtShadowApply = 1u, kRtAoTrace = 2u, kRtAoApply = 3u, kRtBounceTrace = 4u,
           kRtBounceApply = 5u, kRtReflectTrace = 6u, kRtReflectApply = 7u;

vec3 rt_oct_decode(vec2 e)
{
	vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
	if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
	return normalize(n);
}

int rt_wrap(int v, uint mode, int size, uint region)   // GS wrap modes (as native_draw.frag)
{
	int lo = int(region & 1023u), hi = int((region >> 10u) & 1023u);
	if (mode == 0u) return v & (size - 1);
	if (mode == 1u) return clamp(v, 0, size - 1);
	if (mode == 2u) return clamp(v, lo, hi);
	return (v & lo) | hi;
}

// does the candidate triangle show at its hit point (its draw's alpha test, as native_shadow.frag)?
bool rt_shows(uint prim, vec2 bary)
{
	const uint i0 = prim * 3u;
	const uint state = uint(rt_verts.v[i0].w);
	if (state == 0u)
		return true;   // solid
	CasterState st = rt_states.s[state - 1u];
	if ((st.rule & 0x80000000u) != 0u)
		return true;   // a textured solid (its texels serve the bounce light's colour only)
	vec2 t = rt_texels.t[i0] * (1.0 - bary.x - bary.y) + rt_texels.t[i0 + 1u] * bary.x + rt_texels.t[i0 + 2u] * bary.y;
	ivec2 size = ivec2(1) << ivec2(int((st.tex0 >> 26u) & 15u), int(st.tex1 & 15u));
	ivec2 p = ivec2(floor(t));
	uint x = uint(rt_wrap(p.x, st.rule & 3u, size.x, st.region_u)), y = uint(rt_wrap(p.y, (st.rule >> 2u) & 3u, size.y, st.region_v));
	uint c = tx_decode(x, y, st.tex0 & 0x3fffu, (st.tex0 >> 14u) & 63u, (st.tex0 >> 20u) & 63u, (st.tex1 >> 4u) & 0x3fffu,
	                   (st.tex1 >> 18u) & 15u, st.texa & 255u, (st.texa >> 8u) & 255u, ((st.tex1 >> 22u) & 1u) != 0u,
	                   registers.rt_info.x * 4u - 1u);
	uint a = c >> 24u, ref = (st.rule >> 8u) & 255u;
	if ((st.rule & 16u) != 0u)
	{
		switch ((st.rule >> 5u) & 7u)
		{
		case 0u: return false;
		case 1u: return true;
		case 2u: return a < ref;
		case 3u: return a <= ref;
		case 4u: return a == ref;
		case 5u: return a >= ref;
		case 6u: return a > ref;
		default: return a != ref;
		}
	}
	return a >= 0x40u;
}

// the scene's parts (instance masks): the objects (characters, weapons, buildings, trees, fences) and the ground
const uint kRtObjects = 1u, kRtGround = 2u, kRtAll = 3u;
// issue 123: the last hit's instance turn (model space -> view space; the frame's own triangles: none). The world
// cache's models keep their triangles in model space, placed by their instances; rt_normal turns their faces.
mat3 rt_hit_basis = mat3(1.0);
// the nearest hit along a ray (t in 0..tMax) among the parts in mask, cut-outs respected; false: nothing. prim / bary:
// the hit triangle (its index in the buffers: its part's first triangle + its index in the part)
bool rt_trace(vec3 o, vec3 d, float tMin, float tMax, bool first, uint mask, out float t, out uint prim, out vec2 bary)
{
	rayQueryEXT q;
	rayQueryInitializeEXT(q, uScene, first ? gl_RayFlagsTerminateOnFirstHitEXT : gl_RayFlagsNoneEXT, mask, o, tMin, d, tMax);
	while (rayQueryProceedEXT(q))
		if (rayQueryGetIntersectionTypeEXT(q, false) == gl_RayQueryCandidateIntersectionTriangleEXT &&
		    rt_shows(uint(rayQueryGetIntersectionInstanceCustomIndexEXT(q, false) + rayQueryGetIntersectionPrimitiveIndexEXT(q, false)),
		             rayQueryGetIntersectionBarycentricsEXT(q, false)))
			rayQueryConfirmIntersectionEXT(q);
	t = 0.0; prim = 0u; bary = vec2(0.0);
	if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT)
		return false;
	t = rayQueryGetIntersectionTEXT(q, true);
	rt_hit_basis = mat3(rayQueryGetIntersectionObjectToWorldEXT(q, true));
	prim = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(q, true) + rayQueryGetIntersectionPrimitiveIndexEXT(q, true));
	bary = rayQueryGetIntersectionBarycentricsEXT(q, true);
	return true;
}
// Issue 143: the ground blocks rays too, but not the stretch right after a ray's start. The picture's ground can lie
// off the traced ground under it (the relief of the fine near cells, up to about 8 view units; the depth's own
// precision far away), so a ray counts the ground only once it has risen a clear height over its start's surface:
// the distance along a ray d from a surface with normal n at view depth z until then.
float rt_ground_from(vec3 n, vec3 d, float z) { return (10.0 + z * 0.0005) / max(dot(n, d), 0.05); }
// blocked by an object, or by the ground from groundFrom on (a negative groundFrom: objects only)
bool rt_blocked(vec3 o, vec3 d, float tMin, float tMax, float groundFrom)
{
	float t; uint prim; vec2 bary;
	if (rt_trace(o, d, tMin, tMax, true, kRtObjects, t, prim, bary))
		return true;
	return groundFrom >= 0.0 && groundFrom < tMax && rt_trace(o, d, max(tMin, groundFrom), tMax, true, kRtGround, t, prim, bary);
}
// the hit triangle's face direction (towards the ray's start)
vec3 rt_normal(uint prim, vec3 d)
{
	vec3 a = rt_verts.v[prim * 3u].xyz, b = rt_verts.v[prim * 3u + 1u].xyz, c = rt_verts.v[prim * 3u + 2u].xyz;
	vec3 n = rt_hit_basis * cross(b - a, c - a);   // (the turn of a rigid placement with one scale: no inverse needed)
	n = dot(n, n) > 1e-20 ? normalize(n) : -d;
	return dot(n, d) > 0.0 ? -n : n;
}

// the pixel's view position and surface direction (from the neighbours' depth, as native_ao.comp); false: no depth
vec3 rt_position(ivec2 X, out bool ok)
{
	float d = view_depth(gs_z(X));
	ok = d > 0.0 && gs_z(X) > 1.5;   // GS Z 0 / 1: nothing drawn or the sky (DW5's depth reset leaves 1)
	return view_position(gs_position(clamp_pixel(X)), d);
}
bool rt_surface(ivec2 X, out vec3 P, out vec3 n)
{
	bool ok, okx0, okx1, oky0, oky1;
	P = rt_position(X, ok);
	n = vec3(0.0, 0.0, -1.0);
	if (!ok)
		return false;
	vec3 X0 = rt_position(X - ivec2(1, 0), okx0), X1 = rt_position(X + ivec2(1, 0), okx1);
	vec3 Y0 = rt_position(X - ivec2(0, 1), oky0), Y1 = rt_position(X + ivec2(0, 1), oky1);
	vec3 dx = (okx1 && (!okx0 || abs(X1.z - P.z) < abs(P.z - X0.z))) ? X1 - P : P - X0;
	vec3 dy = (oky1 && (!oky0 || abs(Y1.z - P.z) < abs(P.z - Y0.z))) ? Y1 - P : P - Y0;
	vec3 m = cross(dy, dx);
	if (dot(m, m) < 1e-12)
		return false;
	n = normalize(m);
	if (dot(n, P) > 0.0)
		n = -n;   // towards the camera
	return true;
}
// a ray's start just off the surface (the depth's own precision grows with the distance)
vec3 rt_origin(vec3 P, vec3 n) { return P + n * max(1.0, P.z * 0.002); }

// noise: a 4x4 tile turned each frame (the smoothing step and TAA average it), and a second number from a hash
float rt_noise(ivec2 X, uint i)
{
	const uint kTile[16] = uint[16](0u, 8u, 2u, 10u, 12u, 4u, 14u, 6u, 3u, 11u, 1u, 9u, 15u, 7u, 13u, 5u);
	uint k = (kTile[(X.y & 3) * 4 + (X.x & 3)] + registers.rt_info.y * 7u + i * 5u) & 15u;
	return (float(k) + 0.5) / 16.0;
}
float rt_hash(ivec2 X, uint i)
{
	uint h = uint(X.x) * 1973u + uint(X.y) * 9277u + (registers.rt_info.y * 4u + i) * 26699u;
	h = (h ^ (h >> 13u)) * 0x5bd1e995u;
	return float((h ^ (h >> 15u)) & 0xFFFFu) / 65536.0;
}
// a direction around n: a cosine-weighted one over the hemisphere (cone 1), or within a cone of that tangent
vec3 rt_around(vec3 n, float u1, float u2, float cone)
{
	vec3 t = normalize(abs(n.y) < 0.9 ? cross(n, vec3(0, 1, 0)) : cross(n, vec3(1, 0, 0)));
	vec3 b = cross(n, t);
	float a = u1 * 6.2831853;
	if (cone >= 1.0)
	{
		float r = sqrt(u2);
		return normalize(t * (r * cos(a)) + b * (r * sin(a)) + n * sqrt(max(1.0 - u2, 0.0)));
	}
	float r = cone * sqrt(u2);
	return normalize(n + t * (r * cos(a)) + b * (r * sin(a)));
}
