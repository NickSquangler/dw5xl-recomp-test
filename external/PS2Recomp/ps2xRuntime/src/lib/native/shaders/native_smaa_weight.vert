#version 450
#extension GL_GOOGLE_include_directive : require
// Issue 101 M3: SMAA 2/3, blending weights (Granite's smaa_blend_weight.vert)
#define SMAA_INCLUDE_VS 1
#define SMAA_INCLUDE_PS 0
#include "native_smaa.h"
layout(location = 0) out vec2 vTex;
layout(location = 1) out vec2 vPixCoord;
layout(location = 2) out vec4 vOffset0;
layout(location = 3) out vec4 vOffset1;
layout(location = 4) out vec4 vOffset2;
void main()
{
    vTex = fullscreenTexcoord();
    vec4 o[3];
    SMAABlendingWeightCalculationVS(vTex, vPixCoord, o);
    vOffset0 = o[0]; vOffset1 = o[1]; vOffset2 = o[2];
}
