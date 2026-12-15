// Issue 101 M3: ANTI-ALIASING SMAA, the reference SMAA (SMAA.hlsl by Jimenez et al., MIT, from Granite's
// assets/shaders/post, the parallel-gs checkout's Granite: tools/native_shaders.sh adds it to the include path),
// set up as Granite's smaa_common.h does: the picture's 1/width, 1/height, width, height as push constants.
#ifndef NATIVE_SMAA_H
#define NATIVE_SMAA_H
layout(std430, push_constant) uniform Registers
{
    vec4 rt_metrics;
} registers;
#define SMAA_RT_METRICS registers.rt_metrics
#define SMAA_GLSL_4
#define SMAA_PRESET_HIGH
#include "SMAA.hlsl"

#if SMAA_INCLUDE_VS
// one triangle over the whole picture (no vertex buffer); texture coordinates from the top-left corner
vec2 fullscreenTexcoord()
{
    const vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    return p;
}
#endif
#endif
