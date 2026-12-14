// DW5XL fork, issue 101 (phase 2 effects; A1 2026-12-14: on the high-resolution picture): shared by the passes over
// what has been drawn so far this frame (native_shadow_apply.comp, native_ao.comp, native_gi.comp). They work on the
// frame buffer's picture (colour, a storage image) and its depth (Z / 2^32, sampled), at the picture's resolution:
// hires pixel X stands for the GS position X / k (as the draws map it).
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0, rgba8) uniform image2D uColor;
layout(set = 0, binding = 1) uniform sampler2D uDepth;
layout(std140, set = 0, binding = 2) uniform Shadow { vec4 rows[3]; vec4 params; } shadow;   // strength, ground bias, texel, character bias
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
} registers;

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
