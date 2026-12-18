#version 450
// DW5XL fork, issue 101: a natively drawn batch with the PS2's look. Positions come from the game's 3D mesh or
// from the GS vertices (GS pixels); colour, STQ and fog are the program's own per-vertex output. The GS
// interpolates all of them linearly on screen, hence noperspective. Each vertex names its draw's state (aPos.w).
layout(location = 0) in vec4 aPos;      // x, y (GS pixels), depth (Z / 2^32), index into the draw states
layout(location = 1) in vec4 aColor;    // RGBA bytes / 255
layout(location = 2) in vec4 aSTQF;     // S, T, Q (or U, V texels and 1 with FST), fog / 255
layout(location = 3) in vec4 aNormal;   // view-space normal (the program's weighted normal)
layout(location = 4) in vec4 aView;     // view-space position (shadows)

layout(push_constant) uniform Registers
{
	vec2 offset;        // + 0.5 - this sample's position in the pixel - the rectangle's corner
	vec2 scale;         // 2 / rectangle size
	uint pass;          // native_draw.frag
	uint vram_words;
} registers;

// Issue 142 (one depth): the draw's depth mapping (the last field of native_draw.frag's DrawState): the depth
// picture holds aPos.z * scale + bias = 1 / view depth for a draw whose layer's camera is known (GS Z is linear in
// 1 / depth), else aPos.z itself (scale 1, bias 0).
struct DrawState { uint words[20]; vec4 rest[5]; vec4 depth_map; };
layout(std430, set = 0, binding = 4) readonly buffer States { DrawState s[]; } states;

layout(location = 0) noperspective out vec4 vColor;
layout(location = 1) noperspective out vec4 vSTQF;
layout(location = 2) out vec3 vNormal;
layout(location = 3) out float vNormalLength;
layout(location = 4) out vec3 vView;
layout(location = 5) flat out uint vState;
// issue 131: the view position over its depth and 1 / depth, interpolated on screen: their ratio is the position
// interpolated with perspective (vView, with w 1, is interpolated on screen; exact on small triangles only)
layout(location = 6) noperspective out vec4 vViewQ;

void main()
{
	vec2 p = (aPos.xy + registers.offset) * registers.scale - 1.0;
	vec4 dm = states.s[uint(aPos.w)].depth_map;
	gl_Position = vec4(p, aPos.z * dm.x + dm.y, 1.0);
	vColor = aColor;
	vSTQF = aSTQF;
	vNormal = aNormal.xyz;
	vNormalLength = length(aNormal.xyz);   // the weighted normal's length is part of the game's shading
	vView = aView.xyz;
	vState = uint(aPos.w);
	vViewQ = aView.z > 1e-6 ? vec4(aView.xyz / aView.z, 1.0 / aView.z) : vec4(0.0);
}
