#version 450
#extension GL_GOOGLE_include_directive : require
precision highp float;
precision highp int;
// Issue 101 M3: SMAA 1/3, edges from the picture's luma (Granite's smaa_edge_detection.frag)
#define SMAA_INCLUDE_VS 0
#define SMAA_INCLUDE_PS 1
#include "native_smaa.h"
layout(set = 0, binding = 0) uniform sampler2D ColorTex;
layout(location = 0) in vec2 vTex;
layout(location = 1) in vec4 vOffset0;
layout(location = 2) in vec4 vOffset1;
layout(location = 3) in vec4 vOffset2;
layout(location = 0) out vec2 Edges;
void main()
{
    Edges = SMAALumaEdgeDetectionPS(vTex, vec4[](vOffset0, vOffset1, vOffset2), ColorTex);
}
