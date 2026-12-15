#version 450
#extension GL_GOOGLE_include_directive : require
// Issue 101 M3: SMAA 1/3, edges (luma), as Granite's smaa_edge_detection.vert
#define SMAA_INCLUDE_VS 1
#define SMAA_INCLUDE_PS 0
#include "native_smaa.h"
layout(location = 0) out vec2 vTex;
layout(location = 1) out vec4 vOffset0;
layout(location = 2) out vec4 vOffset1;
layout(location = 3) out vec4 vOffset2;
void main()
{
    vTex = fullscreenTexcoord();
    vec4 o[3];
    SMAAEdgeDetectionVS(vTex, o);
    vOffset0 = o[0]; vOffset1 = o[1]; vOffset2 = o[2];
}
