#version 450
// Issue 101 A3.2: the window's picture, sampled (nearest at 1x, linear when it is scaled).
layout(set = 0, binding = 0) uniform sampler2D u_picture;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;
void main()
{
    o_color = vec4(texture(u_picture, v_uv).rgb, 1.0);
}
