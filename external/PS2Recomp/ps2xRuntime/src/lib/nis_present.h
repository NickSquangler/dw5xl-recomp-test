// SPDX-License-Identifier: GPL-3.0-only AND MIT
// DW5XL: NVIDIA Image Scaling (NIS) for the window's present pass: PC SETTINGS' UPSCALER.
//
// kNisPresentShader is NIS v1.0.3's scaler (NVScaler in NIS_Scaler.h, SDR, full precision) ported to a GLSL 330
// fragment shader: the same 6x6 luma support, edge map, directional filters and 64-phase filter banks (NIS_Config.h's
// coef_scale / coef_usm), evaluated per output pixel instead of per compute tile. Checked against NVIDIA's compute
// shader with tools/debug/nis_check.py: identical output (< 0.0001/255) at 1.5x, 2x and 2.4x, sharpness 0, 0.5 and 1.
// NIS is MIT licensed, Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES: third_party/nis/LICENSE.txt.
#pragma once

#include <algorithm>

namespace ps2x::nis
{
// NVScalerUpdateConfig's SDR constants for a sharpness of 0..1 (NVIDIA's default 0.5).
struct Constants
{
    float detectRatio, detectThres, minContrastRatio, ratioNorm, contrastBoost, eps;
    float sharpStartY, sharpScaleY, sharpStrengthScale, sharpStrengthMin, sharpLimitScale, sharpLimitMin;
};
inline Constants constants(float sharpness)
{
    const float s = std::clamp(sharpness, 0.0f, 1.0f) - 0.5f;
    const float maxScale = s >= 0.0f ? 1.25f : 1.75f, minScale = s >= 0.0f ? 1.25f : 1.0f, limitScale = s >= 0.0f ? 1.25f : 1.0f;
    const float strengthMin = std::max(0.0f, 0.4f + s * minScale * 1.2f), strengthMax = 1.6f + s * maxScale * 1.8f;
    const float limitMin = std::max(0.1f, 0.14f + s * limitScale * 0.32f), limitMax = 0.5f + s * limitScale * 0.6f;
    Constants c{};
    c.detectRatio = 2.0f * 1127.0f / 1024.0f;
    c.detectThres = 64.0f / 1024.0f;
    c.minContrastRatio = 2.0f;
    c.ratioNorm = 1.0f / (10.0f - 2.0f);
    c.contrastBoost = 1.0f;
    c.eps = 1.0f / 255.0f;
    c.sharpStartY = 0.45f;
    c.sharpScaleY = 1.0f / (0.9f - 0.45f);
    c.sharpStrengthScale = strengthMax - strengthMin;
    c.sharpStrengthMin = strengthMin;
    c.sharpLimitScale = limitMax - limitMin;
    c.sharpLimitMin = limitMin;
    return c;
}

// Uniforms: texture0 (the picture, bilinear), srcSize (its texels; texture0 may be padded), texSize (texture0's size),
// fragToSrc (source position of a window pixel: fragCoord.x * x + y, fragCoord.y * z + w) and the Constants by name.
inline constexpr const char *kNisPresentShader =
R"NIS(#version 330
// DW5XL: NVIDIA Image Scaling (NIS) v1.0.3 scaler (NVScaler, SDR, full precision) as a fragment shader for the
// window's present pass. A port of NIS_Scaler.h / NIS_Config.h (MIT License, Copyright (c) 2022 NVIDIA
// CORPORATION & AFFILIATES): the same 6x6 support, edge map, directional filters and 64-phase filter banks, per
// output pixel instead of per compute tile. See third_party/nis/LICENSE.txt.
in vec2 fragTexCoord;
in vec4 fragColor;
out vec4 finalColor;
uniform sampler2D texture0;     // bilinear
uniform vec2 srcSize;           // the picture's texels in texture0 (it may be padded)
uniform vec2 texSize;           // texture0's size
uniform vec4 fragToSrc;         // source position of a window pixel: (fragCoord.x * x + y, fragCoord.y * z + w)
uniform float kDetectRatio, kDetectThres, kMinContrastRatio, kRatioNorm, kContrastBoost, kEps;
uniform float kSharpStartY, kSharpScaleY, kSharpStrengthScale, kSharpStrengthMin, kSharpLimitScale, kSharpLimitMin;

const float kCoefScale[384] = float[](
    0.0, 0.0, 1.0000, 0.0, 0.0, 0.0,
    0.0029, -0.0127, 1.0000, 0.0132, -0.0034, 0.0,
    0.0063, -0.0249, 0.9985, 0.0269, -0.0068, 0.0,
    0.0088, -0.0361, 0.9956, 0.0415, -0.0103, 0.0005,
    0.0117, -0.0474, 0.9932, 0.0562, -0.0142, 0.0005,
    0.0142, -0.0576, 0.9897, 0.0713, -0.0181, 0.0005,
    0.0166, -0.0674, 0.9844, 0.0874, -0.0220, 0.0010,
    0.0186, -0.0762, 0.9785, 0.1040, -0.0264, 0.0015,
    0.0205, -0.0850, 0.9727, 0.1206, -0.0308, 0.0020,
    0.0225, -0.0928, 0.9648, 0.1382, -0.0352, 0.0024,
    0.0239, -0.1006, 0.9575, 0.1558, -0.0396, 0.0029,
    0.0254, -0.1074, 0.9487, 0.1738, -0.0439, 0.0034,
    0.0264, -0.1138, 0.9390, 0.1929, -0.0488, 0.0044,
    0.0278, -0.1191, 0.9282, 0.2119, -0.0537, 0.0049,
    0.0288, -0.1245, 0.9170, 0.2310, -0.0581, 0.0059,
    0.0293, -0.1294, 0.9058, 0.2510, -0.0630, 0.0063,
    0.0303, -0.1333, 0.8926, 0.2710, -0.0679, 0.0073,
    0.0308, -0.1367, 0.8789, 0.2915, -0.0728, 0.0083,
    0.0308, -0.1401, 0.8657, 0.3120, -0.0776, 0.0093,
    0.0313, -0.1426, 0.8506, 0.3330, -0.0825, 0.0103,
    0.0313, -0.1445, 0.8354, 0.3540, -0.0874, 0.0112,
    0.0313, -0.1460, 0.8193, 0.3755, -0.0923, 0.0122,
    0.0313, -0.1470, 0.8022, 0.3965, -0.0967, 0.0137,
    0.0308, -0.1479, 0.7856, 0.4185, -0.1016, 0.0146,
    0.0303, -0.1479, 0.7681, 0.4399, -0.1060, 0.0156,
    0.0298, -0.1479, 0.7505, 0.4614, -0.1104, 0.0166,
    0.0293, -0.1470, 0.7314, 0.4829, -0.1147, 0.0181,
    0.0288, -0.1460, 0.7119, 0.5049, -0.1187, 0.0190,
    0.0278, -0.1445, 0.6929, 0.5264, -0.1226, 0.0200,
    0.0273, -0.1431, 0.6724, 0.5479, -0.1260, 0.0215,
    0.0264, -0.1411, 0.6528, 0.5693, -0.1299, 0.0225,
    0.0254, -0.1387, 0.6323, 0.5903, -0.1328, 0.0234,
    0.0244, -0.1357, 0.6113, 0.6113, -0.1357, 0.0244,
    0.0234, -0.1328, 0.5903, 0.6323, -0.1387, 0.0254,
    0.0225, -0.1299, 0.5693, 0.6528, -0.1411, 0.0264,
    0.0215, -0.1260, 0.5479, 0.6724, -0.1431, 0.0273,
    0.0200, -0.1226, 0.5264, 0.6929, -0.1445, 0.0278,
    0.0190, -0.1187, 0.5049, 0.7119, -0.1460, 0.0288,
    0.0181, -0.1147, 0.4829, 0.7314, -0.1470, 0.0293,
    0.0166, -0.1104, 0.4614, 0.7505, -0.1479, 0.0298,
    0.0156, -0.1060, 0.4399, 0.7681, -0.1479, 0.0303,
    0.0146, -0.1016, 0.4185, 0.7856, -0.1479, 0.0308,
    0.0137, -0.0967, 0.3965, 0.8022, -0.1470, 0.0313,
    0.0122, -0.0923, 0.3755, 0.8193, -0.1460, 0.0313,
    0.0112, -0.0874, 0.3540, 0.8354, -0.1445, 0.0313,
    0.0103, -0.0825, 0.3330, 0.8506, -0.1426, 0.0313,
    0.0093, -0.0776, 0.3120, 0.8657, -0.1401, 0.0308,
    0.0083, -0.0728, 0.2915, 0.8789, -0.1367, 0.0308,
    0.0073, -0.0679, 0.2710, 0.8926, -0.1333, 0.0303,
    0.0063, -0.0630, 0.2510, 0.9058, -0.1294, 0.0293,
    0.0059, -0.0581, 0.2310, 0.9170, -0.1245, 0.0288,
    0.0049, -0.0537, 0.2119, 0.9282, -0.1191, 0.0278,
    0.0044, -0.0488, 0.1929, 0.9390, -0.1138, 0.0264,
    0.0034, -0.0439, 0.1738, 0.9487, -0.1074, 0.0254,
    0.0029, -0.0396, 0.1558, 0.9575, -0.1006, 0.0239,
    0.0024, -0.0352, 0.1382, 0.9648, -0.0928, 0.0225,
    0.0020, -0.0308, 0.1206, 0.9727, -0.0850, 0.0205,
    0.0015, -0.0264, 0.1040, 0.9785, -0.0762, 0.0186,
    0.0010, -0.0220, 0.0874, 0.9844, -0.0674, 0.0166,
    0.0005, -0.0181, 0.0713, 0.9897, -0.0576, 0.0142,
    0.0005, -0.0142, 0.0562, 0.9932, -0.0474, 0.0117,
    0.0005, -0.0103, 0.0415, 0.9956, -0.0361, 0.0088,
    0.0, -0.0068, 0.0269, 0.9985, -0.0249, 0.0063,
    0.0, -0.0034, 0.0132, 1.0000, -0.0127, 0.0029
);
)NIS"
R"NIS(const float kCoefUsm[384] = float[](
    0.0, -0.6001, 1.2002, -0.6001, 0.0, 0.0,
    0.0029, -0.6084, 1.1987, -0.5903, -0.0029, 0.0,
    0.0049, -0.6147, 1.1958, -0.5791, -0.0068, 0.0005,
    0.0073, -0.6196, 1.1890, -0.5659, -0.0103, 0.0,
    0.0093, -0.6235, 1.1802, -0.5513, -0.0151, 0.0,
    0.0112, -0.6265, 1.1699, -0.5352, -0.0195, 0.0005,
    0.0122, -0.6270, 1.1582, -0.5181, -0.0259, 0.0005,
    0.0142, -0.6284, 1.1455, -0.5005, -0.0317, 0.0005,
    0.0156, -0.6265, 1.1274, -0.4790, -0.0386, 0.0005,
    0.0166, -0.6235, 1.1089, -0.4570, -0.0454, 0.0010,
    0.0176, -0.6187, 1.0879, -0.4346, -0.0532, 0.0010,
    0.0181, -0.6138, 1.0659, -0.4102, -0.0615, 0.0015,
    0.0190, -0.6069, 1.0405, -0.3843, -0.0698, 0.0015,
    0.0195, -0.6006, 1.0161, -0.3574, -0.0796, 0.0020,
    0.0200, -0.5928, 0.9893, -0.3286, -0.0898, 0.0024,
    0.0200, -0.5820, 0.9580, -0.2988, -0.1001, 0.0029,
    0.0200, -0.5728, 0.9292, -0.2690, -0.1104, 0.0034,
    0.0200, -0.5620, 0.8975, -0.2368, -0.1226, 0.0039,
    0.0205, -0.5498, 0.8643, -0.2046, -0.1343, 0.0044,
    0.0200, -0.5371, 0.8301, -0.1709, -0.1465, 0.0049,
    0.0195, -0.5239, 0.7944, -0.1367, -0.1587, 0.0054,
    0.0195, -0.5107, 0.7598, -0.1021, -0.1724, 0.0059,
    0.0190, -0.4966, 0.7231, -0.0649, -0.1865, 0.0063,
    0.0186, -0.4819, 0.6846, -0.0288, -0.1997, 0.0068,
    0.0186, -0.4668, 0.6460, 0.0093, -0.2144, 0.0073,
    0.0176, -0.4507, 0.6055, 0.0479, -0.2290, 0.0083,
    0.0171, -0.4370, 0.5693, 0.0859, -0.2446, 0.0088,
    0.0161, -0.4199, 0.5283, 0.1255, -0.2598, 0.0098,
    0.0161, -0.4048, 0.4883, 0.1655, -0.2754, 0.0103,
    0.0151, -0.3887, 0.4497, 0.2041, -0.2910, 0.0107,
    0.0142, -0.3711, 0.4072, 0.2446, -0.3066, 0.0117,
    0.0137, -0.3555, 0.3672, 0.2852, -0.3228, 0.0122,
    0.0132, -0.3394, 0.3262, 0.3262, -0.3394, 0.0132,
    0.0122, -0.3228, 0.2852, 0.3672, -0.3555, 0.0137,
    0.0117, -0.3066, 0.2446, 0.4072, -0.3711, 0.0142,
    0.0107, -0.2910, 0.2041, 0.4497, -0.3887, 0.0151,
    0.0103, -0.2754, 0.1655, 0.4883, -0.4048, 0.0161,
    0.0098, -0.2598, 0.1255, 0.5283, -0.4199, 0.0161,
    0.0088, -0.2446, 0.0859, 0.5693, -0.4370, 0.0171,
    0.0083, -0.2290, 0.0479, 0.6055, -0.4507, 0.0176,
    0.0073, -0.2144, 0.0093, 0.6460, -0.4668, 0.0186,
    0.0068, -0.1997, -0.0288, 0.6846, -0.4819, 0.0186,
    0.0063, -0.1865, -0.0649, 0.7231, -0.4966, 0.0190,
    0.0059, -0.1724, -0.1021, 0.7598, -0.5107, 0.0195,
    0.0054, -0.1587, -0.1367, 0.7944, -0.5239, 0.0195,
    0.0049, -0.1465, -0.1709, 0.8301, -0.5371, 0.0200,
    0.0044, -0.1343, -0.2046, 0.8643, -0.5498, 0.0205,
    0.0039, -0.1226, -0.2368, 0.8975, -0.5620, 0.0200,
    0.0034, -0.1104, -0.2690, 0.9292, -0.5728, 0.0200,
    0.0029, -0.1001, -0.2988, 0.9580, -0.5820, 0.0200,
    0.0024, -0.0898, -0.3286, 0.9893, -0.5928, 0.0200,
    0.0020, -0.0796, -0.3574, 1.0161, -0.6006, 0.0195,
    0.0015, -0.0698, -0.3843, 1.0405, -0.6069, 0.0190,
    0.0015, -0.0615, -0.4102, 1.0659, -0.6138, 0.0181,
    0.0010, -0.0532, -0.4346, 1.0879, -0.6187, 0.0176,
    0.0010, -0.0454, -0.4570, 1.1089, -0.6235, 0.0166,
    0.0005, -0.0386, -0.4790, 1.1274, -0.6265, 0.0156,
    0.0005, -0.0317, -0.5005, 1.1455, -0.6284, 0.0142,
    0.0005, -0.0259, -0.5181, 1.1582, -0.6270, 0.0122,
    0.0005, -0.0195, -0.5352, 1.1699, -0.6265, 0.0112,
    0.0, -0.0151, -0.5513, 1.1802, -0.6235, 0.0093,
    0.0, -0.0103, -0.5659, 1.1890, -0.6196, 0.0073,
    0.0005, -0.0068, -0.5791, 1.1958, -0.6147, 0.0049,
    0.0, -0.0029, -0.5903, 1.1987, -0.6084, 0.0029
);

)NIS"
R"NIS(float getY(vec3 c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }
float lumaAt(int x, int y)
{
    ivec2 p = clamp(ivec2(x, y), ivec2(0), ivec2(srcSize) - 1);
    return getY(texelFetch(texture0, p, 0).rgb);
}

float P[36];   // the 6x6 luma support, row-major: P[i * 6 + j] = rows i, columns j
float p(int i, int j) { return P[i * 6 + j]; }

vec4 edgeMap(int i, int j)   // GetEdgeMap over the 3x3 luma centred on support (i + 2, j + 2)
{
    float a00 = p(i + 1, j + 1), a01 = p(i + 1, j + 2), a02 = p(i + 1, j + 3);
    float a10 = p(i + 2, j + 1), a12 = p(i + 2, j + 3);
    float a20 = p(i + 3, j + 1), a21 = p(i + 3, j + 2), a22 = p(i + 3, j + 3);
    float g_0 = abs(a00 + a01 + a02 - a20 - a21 - a22);
    float g_45 = abs(a10 + a00 + a01 - a21 - a22 - a12);
    float g_90 = abs(a00 + a10 + a20 - a02 - a12 - a22);
    float g_135 = abs(a10 + a20 + a21 - a01 - a02 - a12);
    float g_0_90_max = max(g_0, g_90), g_0_90_min = min(g_0, g_90);
    float g_45_135_max = max(g_45, g_135), g_45_135_min = min(g_45, g_135);
    if (g_0_90_max + g_45_135_max == 0.0) return vec4(0.0);
    float e_0_90 = min(g_0_90_max / (g_0_90_max + g_45_135_max), 1.0);
    float e_45_135 = 1.0 - e_0_90;
    bool c_0_90 = (g_0_90_max > (g_0_90_min * kDetectRatio)) && (g_0_90_max > kDetectThres) && (g_0_90_max > g_45_135_min);
    bool c_45_135 = (g_45_135_max > (g_45_135_min * kDetectRatio)) && (g_45_135_max > kDetectThres) && (g_45_135_max > g_0_90_min);
    bool c_g_0_90 = g_0_90_max == g_0;
    bool c_g_45_135 = g_45_135_max == g_45;
    float f_e_0_90 = (c_0_90 && c_45_135) ? e_0_90 : 1.0;
    float f_e_45_135 = (c_0_90 && c_45_135) ? e_45_135 : 1.0;
    return vec4((c_0_90 && c_g_0_90) ? f_e_0_90 : 0.0, (c_0_90 && !c_g_0_90) ? f_e_0_90 : 0.0,
                (c_45_135 && c_g_45_135) ? f_e_45_135 : 0.0, (c_45_135 && !c_g_45_135) ? f_e_45_135 : 0.0);
}

float calcLTI(float p0, float p1, float p2, float p3, float p4, float p5, int phase)
{
    bool selector = phase <= 32;
    float sel = selector ? p0 : p3;
    float a_min = min(min(p1, p2), sel), a_max = max(max(p1, p2), sel);
    sel = selector ? p2 : p5;
    float b_min = min(min(p3, p4), sel), b_max = max(max(p3, p4), sel);
    float a_cont = a_max - a_min, b_cont = b_max - b_min;
    float cont_ratio = max(a_cont, b_cont) / (min(a_cont, b_cont) + kEps);
    return (1.0 - clamp((cont_ratio - kMinContrastRatio) * kRatioNorm, 0.0, 1.0)) * kContrastBoost;
}

float evalPoly6(float q[6], int phase)
{
    float y = 0.0, y_usm = 0.0;
    for (int i = 0; i < 6; ++i) y += kCoefScale[phase * 6 + i] * q[i];
    for (int i = 0; i < 6; ++i) y_usm += kCoefUsm[phase * 6 + i] * q[i];
    float y_scale = 1.0 - clamp((y - kSharpStartY) * kSharpScaleY, 0.0, 1.0);
    float y_sharpness = y_scale * kSharpStrengthScale + kSharpStrengthMin;
    y_usm *= y_sharpness;
    float y_sharpness_limit = (y_scale * kSharpLimitScale + kSharpLimitMin) * y;
    y_usm = min(y_sharpness_limit, max(-y_sharpness_limit, y_usm));
    y_usm *= calcLTI(q[0], q[1], q[2], q[3], q[4], q[5], phase);
    return y + y_usm;
}

void main()
{
    // NIS: src = (dst + 0.5) * scale - 0.5. Exact from the window position (fragTexCoord's interpolation can fall a hair
    // short of a phase boundary); fragTexCoord confirms it, in case the window's coordinates are set up differently.
    vec2 exact = vec2(gl_FragCoord.x * fragToSrc.x + fragToSrc.y, gl_FragCoord.y * fragToSrc.z + fragToSrc.w) - 0.5;
    vec2 interp = fragTexCoord * texSize - 0.5;
    vec2 src = all(lessThan(abs(exact - interp), vec2(0.25))) ? exact : interp;
    vec2 fl = floor(src);
    vec2 f = src - fl;
    int fx_int = int(f.x * 64.0), fy_int = int(f.y * 64.0);
    int ix = int(fl.x), iy = int(fl.y);
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            P[i * 6 + j] = lumaAt(ix - 2 + j, iy - 2 + i);

    vec4 e00 = edgeMap(0, 0), e01 = edgeMap(0, 1), e10 = edgeMap(1, 0), e11 = edgeMap(1, 1);
    vec4 w = mix(mix(e00, e01, f.x), mix(e10, e11, f.x), f.y);

    float opY = 0.0;
    // FilterNormal
    float h_acc = 0.0;
    for (int j = 0; j < 6; ++j)
    {
        float v_acc = 0.0;
        for (int i = 0; i < 6; ++i) v_acc += p(i, j) * kCoefScale[fy_int * 6 + i];
        h_acc += v_acc * kCoefScale[fx_int * 6 + j];
    }
    opY += h_acc * (1.0 - w.x - w.y - w.z - w.w);

    // AddDirFilters
    float q[6];
    if (w.x > 0.0)
    {
        for (int i = 0; i < 6; ++i) q[i] = mix(p(i, 2), p(i, 3), f.x);
        opY += evalPoly6(q, fy_int) * w.x;
    }
    if (w.y > 0.0)
    {
        for (int i = 0; i < 6; ++i) q[i] = mix(p(2, i), p(3, i), f.y);
        opY += evalPoly6(q, fx_int) * w.y;
    }
    if (w.z > 0.0)
    {
        float t[7];
        float b45 = 0.5 + 0.5 * (f.x - f.y);
        t[1] = mix(p(2, 1), p(1, 2), b45);
        t[3] = mix(p(3, 2), p(2, 3), b45);
        t[5] = mix(p(4, 3), p(3, 4), b45);
        b45 = b45 - 0.5;
        bool pos = b45 >= 0.0;
        float a = pos ? p(0, 2) : p(2, 0), b = pos ? p(1, 3) : p(3, 1), c = pos ? p(2, 4) : p(4, 2), d = pos ? p(3, 5) : p(5, 3);
        t[0] = mix(p(1, 1), a, abs(b45));
        t[2] = mix(p(2, 2), b, abs(b45));
        t[4] = mix(p(3, 3), c, abs(b45));
        t[6] = mix(p(4, 4), d, abs(b45));
        float p45 = f.x + f.y;
        int o = 0;
        if (p45 >= 1.0) { o = 1; p45 -= 1.0; }
        for (int i = 0; i < 6; ++i) q[i] = t[i + o];
        opY += evalPoly6(q, int(p45 * 64.0)) * w.z;
    }
    if (w.w > 0.0)
    {
        float t[7];
        float b135 = 0.5 * (f.x + f.y);
        t[1] = mix(p(3, 1), p(4, 2), b135);
        t[3] = mix(p(2, 2), p(3, 3), b135);
        t[5] = mix(p(1, 3), p(2, 4), b135);
        b135 = b135 - 0.5;
        bool pos = b135 >= 0.0;
        float a = pos ? p(5, 2) : p(3, 0), b = pos ? p(4, 3) : p(2, 1), c = pos ? p(3, 4) : p(1, 2), d = pos ? p(2, 5) : p(0, 3);
        t[0] = mix(p(4, 1), a, abs(b135));
        t[2] = mix(p(3, 2), b, abs(b135));
        t[4] = mix(p(2, 3), c, abs(b135));
        t[6] = mix(p(1, 4), d, abs(b135));
        float p135 = 1.0 + (f.x - f.y);
        int o = 0;
        if (p135 >= 1.0) { o = 1; p135 -= 1.0; }
        for (int i = 0; i < 6; ++i) q[i] = t[i + o];
        opY += evalPoly6(q, int(p135 * 64.0)) * w.w;
    }

    vec4 op = texture(texture0, (src + 0.5) * (1.0 / texSize));
    float y = getY(op.rgb);
    finalColor = vec4(clamp(op.rgb + (opY - y), 0.0, 1.0), 1.0);
}
)NIS";
} // namespace ps2x::nis
