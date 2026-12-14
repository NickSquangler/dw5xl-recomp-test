#version 450
// DW5XL fork, issue 101 phase 2: the characters' shadow map, drawn from the game's light (orthographic; depth only).
layout(location = 0) in vec4 aView;   // view-space position (the game camera's space)
layout(push_constant) uniform Registers { vec4 rows[3]; } registers;   // view -> shadow map x, y (-1..1), depth (0..1)
void main()
{
	vec4 p = vec4(aView.xyz, 1.0);
	gl_Position = vec4(dot(registers.rows[0], p), dot(registers.rows[1], p), dot(registers.rows[2], p), 1.0);
}
