#version 450
#extension GL_GOOGLE_include_directive : require
// Issue 101 M3: SMAA 3/3, neighbourhood blending (Granite's smaa_neighbor_blend.vert)
#define SMAA_INCLUDE_VS 1
#define SMAA_INCLUDE_PS 0
#include "native_smaa.h"
layout(location = 0) out vec2 vTex;
layout(location = 1) out vec4 vOffset;
void main()
{
    vTex = fullscreenTexcoord();
    SMAANeighborhoodBlendingVS(vTex, vOffset);
}
