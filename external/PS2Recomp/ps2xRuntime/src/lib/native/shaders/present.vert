#version 450
// Issue 101 A3.2: the window's picture. One triangle over the viewport (the picture's rectangle in the window).
layout(push_constant) uniform Registers
{
    vec2 uv_scale;   // the picture's part of its image (source size / image size)
    uint mode;       // (issue 148 M3: the fragment shader's)
    float paper;
} registers;
layout(location = 0) out vec2 v_uv;
void main()
{
    vec2 pos = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    v_uv = pos * registers.uv_scale;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
