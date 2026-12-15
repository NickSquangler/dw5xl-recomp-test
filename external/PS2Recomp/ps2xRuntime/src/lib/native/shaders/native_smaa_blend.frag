#version 450
#extension GL_GOOGLE_include_directive : require
precision highp float;
precision highp int;
// Issue 101 M3: SMAA 3/3, neighbourhood blending (Granite's smaa_neighbor_blend.frag). Ours: a pixel without blending
// weights keeps its exact value (texel fetch, no filtering round trip), and every pixel keeps its alpha (the PS2's
// alpha in the frame buffer is data the game may read: only the colour is smoothed).
#define SMAA_INCLUDE_VS 0
#define SMAA_INCLUDE_PS 1
#include "native_smaa.h"
layout(set = 0, binding = 0) uniform sampler2D ColorTex;
layout(set = 0, binding = 1) uniform sampler2D BlendTex;
layout(location = 0) in vec2 vTex;
layout(location = 1) in vec4 vOffset;
layout(location = 0) out vec4 Color;
void main()
{
    const vec4 own = texelFetch(ColorTex, ivec2(gl_FragCoord.xy), 0);
    vec4 a;
    a.x = textureLod(BlendTex, vOffset.xy, 0.0).a;
    a.y = textureLod(BlendTex, vOffset.zw, 0.0).g;
    a.wz = textureLod(BlendTex, vTex, 0.0).xz;
    if (dot(a, vec4(1.0)) < 1e-5)
        Color = own;
    else
        Color = vec4(SMAANeighborhoodBlendingPS(vTex, vOffset, ColorTex, BlendTex).rgb, own.a);
}
