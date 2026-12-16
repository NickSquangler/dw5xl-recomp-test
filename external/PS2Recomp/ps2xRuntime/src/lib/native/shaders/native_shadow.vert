#version 450
// DW5XL fork, issue 101 phase 2: the characters' shadow map, drawn from the game's light (orthographic; depth only).
// Issue 110 step 1: w carries the caster's cut-out rule (0: solid, else its index + 1 into the states), aTexel its
// texel coordinate (S/Q x size, or U/16), so the fragment shader leaves out what the game's draw does not show.
layout(location = 0) in vec4 aView;    // view-space position (the game camera's space), w: the cut-out rule
layout(location = 1) in vec2 aTexel;
layout(location = 0) out vec2 vTexel;
layout(location = 1) flat out uint vState;
layout(push_constant) uniform Registers { vec4 rows[3]; uint vram_words; } registers;   // view -> shadow map x, y (-1..1), depth (0..1)
void main()
{
	vec4 p = vec4(aView.xyz, 1.0);
	vTexel = aTexel;
	vState = uint(aView.w);
	gl_Position = vec4(dot(registers.rows[0], p), dot(registers.rows[1], p), dot(registers.rows[2], p), 1.0);
}
