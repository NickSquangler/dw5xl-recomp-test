// DW5XL fork, issue 106: the shadow block and the cascades' lookup, shared by native_draw.frag (characters, the world
// drawn after the ground pass) and native_shadow_apply.comp (the ground). Define SHADOW_CMP_BINDING (the compare
// sampler of the cascades' atlas) before including it.
// rows/params: LOW's single map (issue 101 phase 2/3): view -> map, then strength, ground bias, texel, character bias.
// cascade.x: cascades (0: LOW's map), .y: the blend share at a cascade's end, .z: the fade share at the last one's end.
// split_start/split_end: the view depths each cascade serves; crows: per cascade view -> its map (x, y -1..1, depth);
// cbias: per cascade ground bias, character bias (depth 0..1 units), the atlas texel (1 / size); tile: per cascade its
// place in the atlas (uv offset, uv size).
layout(std140, set = 0, binding = 2) uniform Shadow
{
	vec4 rows[3];
	vec4 params;
	vec4 cascade;
	vec4 split_start;
	vec4 split_end;
	vec4 crows[12];
	vec4 cbias[4];
	vec4 tile[4];
} shadow;
layout(set = 0, binding = SHADOW_CMP_BINDING) uniform sampler2DShadow uShadowCascades;

// Granite's 6 x 6 PCF (assets/shaders/lights/pcf.h, SHADOW_MAP_PCF_KERNEL_WIDE): 9 gathers of 2 x 2 depth
// comparisons, weighted by a smooth kernel around the sample point. 1 = lit, 0 = fully shadowed.
vec4 shadow_pcf_kernel4(vec4 points)
{
	vec4 points2 = points * points;
	return exp2(-0.375 * points2) * (1.0 - points2 / 9.0);
}
vec2 shadow_pcf_kernel2(vec2 points)
{
	vec2 points2 = points * points;
	return exp2(-0.375 * points2) * (1.0 - points2 / 9.0);
}
float shadow_pcf_sum(vec4 kernel) { vec2 s = kernel.xy + kernel.zw; return s.x + s.y; }

float shadow_pcf(vec2 uv, float ref_z, float resolution)
{
	vec2 i_coord = uv * resolution - 1.5;
	vec2 floored_i_coord = floor(i_coord);
	vec2 f_coord = i_coord - floored_i_coord;
	vec2 clip_uv = floored_i_coord / resolution;
	vec4 c00 = textureGather(uShadowCascades, clip_uv, ref_z);
	vec4 c10 = textureGatherOffset(uShadowCascades, clip_uv, ref_z, ivec2(2, 0));
	vec4 c20 = textureGatherOffset(uShadowCascades, clip_uv, ref_z, ivec2(4, 0));
	vec4 c01 = textureGatherOffset(uShadowCascades, clip_uv, ref_z, ivec2(0, 2));
	vec4 c11 = textureGatherOffset(uShadowCascades, clip_uv, ref_z, ivec2(2, 2));
	vec4 c21 = textureGatherOffset(uShadowCascades, clip_uv, ref_z, ivec2(4, 2));
	vec4 c02 = textureGatherOffset(uShadowCascades, clip_uv, ref_z, ivec2(0, 4));
	vec4 c12 = textureGatherOffset(uShadowCascades, clip_uv, ref_z, ivec2(2, 4));
	vec4 c22 = textureGatherOffset(uShadowCascades, clip_uv, ref_z, ivec2(4, 4));
	vec4 horiz0 = f_coord.x + vec4(2.0, 1.0, 0.0, -1.0);
	vec4 vert0 = f_coord.y + vec4(2.0, 1.0, 0.0, -1.0);
	vec2 horiz1 = f_coord.x + vec2(-2.0, -3.0);
	vec2 vert1 = f_coord.y + vec2(-2.0, -3.0);
	vec4 hc0 = shadow_pcf_kernel4(horiz0);
	vec4 vc0 = shadow_pcf_kernel4(vert0);
	vec2 hc1 = shadow_pcf_kernel2(horiz1);
	vec2 vc1 = shadow_pcf_kernel2(vert1);
	float lit = 0.0, total = 0.0;
	vec4 k;
	k = hc0.xyyx * vc0.yyxx; lit += dot(c00, k); total += shadow_pcf_sum(k);
	k = hc0.zwwz * vc0.yyxx; lit += dot(c10, k); total += shadow_pcf_sum(k);
	k = hc1.xyyx * vc0.yyxx; lit += dot(c20, k); total += shadow_pcf_sum(k);
	k = hc0.xyyx * vc0.wwzz; lit += dot(c01, k); total += shadow_pcf_sum(k);
	k = hc0.zwwz * vc0.wwzz; lit += dot(c11, k); total += shadow_pcf_sum(k);
	k = hc1.xyyx * vc0.wwzz; lit += dot(c21, k); total += shadow_pcf_sum(k);
	k = hc0.xyyx * vc1.yyxx; lit += dot(c02, k); total += shadow_pcf_sum(k);
	k = hc0.zwwz * vc1.yyxx; lit += dot(c12, k); total += shadow_pcf_sum(k);
	k = hc1.xyyx * vc1.yyxx; lit += dot(c22, k); total += shadow_pcf_sum(k);
	return lit / total;
}

// how much of the light cascade i keeps from view-space point p (1 = lit)
float shadow_cascade_lit(int i, vec3 p, bool character)
{
	vec4 q = vec4(p, 1.0);
	vec3 l = vec3(dot(shadow.crows[3 * i], q), dot(shadow.crows[3 * i + 1], q), dot(shadow.crows[3 * i + 2], q));
	if (any(greaterThan(abs(l.xy), vec2(1.0))))
		return 1.0;
	// the kernel reaches 3 texels around the point: kept inside this cascade's tile of the atlas
	vec4 tile = shadow.tile[i];
	float texel = shadow.cbias[i].z;
	vec2 uv = clamp(tile.xy + (l.xy * 0.5 + 0.5) * tile.zw, tile.xy + 4.0 * texel, tile.xy + tile.zw - 4.0 * texel);
	// the comparison passes (lit) where the receiver, moved towards the light by the bias, is no farther than the
	// nearest caster; nothing drawn there keeps the cleared 1.0
	float ref_z = min(l.z - (character ? shadow.cbias[i].y : shadow.cbias[i].x), 0.999999);
	return shadow_pcf(uv, ref_z, 1.0 / texel);
}

// the cascades' shadow at view-space point p: 1 lit, 0 fully shadowed; the last fifth of a cascade blends into the next
// and the last cascade's end fades to no shadow (Granite: compute_shadow_cascade)
float shadow_cascades_lit(vec3 p, bool character)
{
	int n = int(shadow.cascade.x + 0.5);
	float z = p.z;
	if (z <= 0.0 || z >= shadow.split_end[n - 1])
		return 1.0;
	int i = 0;
	while (i < n - 1 && z > shadow.split_end[i])
		i++;
	float t = (z - shadow.split_start[i]) / max(shadow.split_end[i] - shadow.split_start[i], 1e-3);
	float lit = shadow_cascade_lit(i, p, character);
	float blend = shadow.cascade.y, fade = shadow.cascade.z;
	if (i < n - 1 && t > 1.0 - blend)
		lit = mix(lit, shadow_cascade_lit(i + 1, p, character), (t - (1.0 - blend)) / blend);
	else if (i == n - 1 && t > 1.0 - fade)
		lit = mix(lit, 1.0, (t - (1.0 - fade)) / fade);
	return lit;
}
