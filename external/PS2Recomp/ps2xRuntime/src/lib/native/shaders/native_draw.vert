#version 450
// DW5XL fork, issue 101: a natively drawn VU1 batch with the PS2's look. Positions come from the game's 3D mesh
// (GS pixels, relative to the rectangle); colour, STQ and fog are the program's own per-vertex output. The GS
// interpolates all of them linearly on screen, hence noperspective.
layout(location = 0) in vec4 aPos;      // x, y (GS pixels from the rectangle's corner), depth (Z / 2^32), unused
layout(location = 1) in vec4 aColor;    // RGBA bytes / 255
layout(location = 2) in vec4 aSTQF;     // S, T, Q (or U, V texels and 1 with FST), fog / 255
layout(location = 3) in vec4 aNormal;   // view-space normal (the program's weighted normal)
layout(location = 4) in vec4 aView;     // view-space position (shadows)

layout(push_constant) uniform Registers
{
	vec2 offset;        // + 0.5 - this sample's position in the pixel
	vec2 scale;         // 2 / rectangle size
	uint flags;
	uint alpha_ref;
	float fix;
	uint fog_color;
	vec2 texel_scale;   // 1 / texture size (FST)
	uint pass;
	vec4 light;         // phase 2, per-pixel lighting (flags bit 16): the view-space light direction
	vec4 light_color;   // the program's vf12
	vec4 ambient;       // vf15
	vec4 max_color;     // vf29
} registers;

layout(location = 0) noperspective out vec4 vColor;
layout(location = 1) noperspective out vec4 vSTQF;
layout(location = 2) out vec3 vNormal;
layout(location = 3) out float vNormalLength;
layout(location = 4) out vec3 vView;

void main()
{
	vec2 p = (aPos.xy + registers.offset) * registers.scale - 1.0;
	gl_Position = vec4(p, aPos.z, 1.0);
	vColor = aColor;
	vSTQF = aSTQF;
	vNormal = aNormal.xyz;
	vNormalLength = length(aNormal.xyz);
	vView = aView.xyz;   // the weighted normal's length is part of the game's shading
}
