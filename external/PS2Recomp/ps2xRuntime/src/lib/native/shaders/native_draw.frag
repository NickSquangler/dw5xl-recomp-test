#version 450
// The GS's texture function, fog, alpha test and output for one natively drawn batch (see native_draw.vert).
layout(location = 0) noperspective in vec4 vColor;
layout(location = 1) noperspective in vec4 vSTQF;
layout(location = 2) in vec3 vNormal;
layout(location = 3) in float vNormalLength;
layout(location = 4) in vec3 vView;

layout(set = 0, binding = 0) uniform sampler2D uTexture;
layout(set = 0, binding = 1) uniform sampler2D uShadow;   // phase 2: the characters' shadow map (flags bit 17)
layout(std140, set = 0, binding = 2) uniform Shadow { vec4 rows[3]; vec4 params; } shadow;   // strength, ground bias, texel, character bias

float shadow_lit()   // 1 in the light, 0 fully in a shadow
{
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

layout(push_constant) uniform Registers
{
	vec2 offset;
	vec2 scale;
	uint flags;         // bit 0 TME, 1-2 TFX, 3 TCC, 4 FGE, 5 FST, 6 ATE, 7-9 ATST, 10 FBA, 11 clamp S, 12 clamp T,
	                    // 13-14 blend factor (0 As, 2 FIX), 16 per-pixel lighting, 17 shadows,
	                    // 18 world lighting (the vertex colour is the program's input colour),
	                    // 19 world drawn after the ground pass: shadowed as the ground is
	uint alpha_ref;
	float fix;          // FIX / 128
	uint fog_color;
	vec2 texel_scale;
	uint pass;
	vec4 light;
	vec4 light_color;
	vec4 ambient;
	vec4 max_color;
} registers;

layout(location = 0) out vec4 FragColor;

bool flag(uint bit) { return (registers.flags & (1u << bit)) != 0u; }

void main()
{
	vec4 cv = vColor * 255.0;
	if (flag(16))
	{
		// Phase 2: the character program's lighting, min(vf12 * max(N.L, 0) + vf15, vf29), at every pixel instead of
		// at the corners (N: the interpolated normal at the corners' length, as the game's weighted normals).
		float len = length(vNormal);
		vec3 n = len > 1e-6 ? vNormal * (vNormalLength / len) : vec3(0.0);
		float nl = max(dot(n, registers.light.xyz), 0.0);
		if (flag(17) && !flag(19))
			nl *= shadow_lit();   // in a shadow: the program's ambient light only
		if (flag(18))   // phase 3, world programs: min(floor(colour * (ambient + light colour * N.L)), 255)
			cv.rgb = min(floor(cv.rgb * (registers.ambient.rgb + registers.light_color.rgb * nl)), registers.max_color.rgb);
		else
			cv.rgb = floor(min(registers.light_color.rgb * nl + registers.ambient.rgb, registers.max_color.rgb) + 0.5);
	}
	vec4 c = cv;
	if (flag(0))
	{
		// As paraLLEl-GS's ubershader (sample_texture): coordinates in the PS2 texture's texels, clamped to the
		// texel centres, snapped to 1/16 texel; an HD replacement is sampled at the same place.
		vec2 size = 1.0 / (registers.texel_scale * 16.0);
		vec2 t = flag(5) ? vSTQF.xy * (1.0 / 16.0) : vSTQF.xy / vSTQF.z * size;
		if (flag(11)) t.x = clamp(t.x, 0.5, size.x - 0.5);
		if (flag(12)) t.y = clamp(t.y, 0.5, size.y - 0.5);
		t = (floor(t * 16.0 + 1.0 / 64.0) + 16.0 / 1024.0) * 0.0625;
		vec4 ct = roundEven(textureLod(uTexture, t / size, 0.0) * 255.0);
		uint tfx = (registers.flags >> 1u) & 3u;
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
	}
	if (flag(17) && (!flag(16) || flag(19)))
		c.rgb *= mix(shadow.params.x, 1.0, shadow_lit());   // corner colours, and the world (19): darkened as the ground is
	c = floor(c);   // the GS works in whole 8-bit steps

	if (flag(4))
	{
		float f = floor(vSTQF.w * 255.0 + 0.5);
		vec3 fog = vec3(unpackUnorm4x8(registers.fog_color).rgb) * 255.0;
		c.rgb = floor(fog + (c.rgb - fog) * f * (1.0 / 256.0) + 0.5);
	}

	if (flag(6))
	{
		uint a = uint(c.a), ref = registers.alpha_ref;
		bool pass;
		switch ((registers.flags >> 7u) & 7u)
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
		if (!pass)
			discard;
	}

	float stored_alpha = flag(10) ? float(uint(c.a) | 0x80u) : c.a;
	if (registers.pass == 1u)
	{
		// blending pass: the colour, and the blend factor in alpha (alpha written by the second pass)
		float factor = ((registers.flags >> 13u) & 3u) == 2u ? registers.fix : c.a / 128.0;
		FragColor = vec4(c.rgb / 255.0, min(factor, 1.0));
	}
	else
		FragColor = vec4(c.rgb, stored_alpha) / 255.0;
}
