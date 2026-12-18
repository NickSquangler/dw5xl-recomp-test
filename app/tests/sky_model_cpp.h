// DW5XL fork, issue 121: just enough of GLSL in C++ to compile native_sky_model.h (the sky's model) on the CPU for the
// unit test, so the test checks the very code the GPU runs.
#pragma once
#include <algorithm>
#include <cmath>

namespace skymodel {
struct vec2 { float x, y; vec2(float a = 0.0f) : x(a), y(a) {} vec2(float a, float b) : x(a), y(b) {} };
struct vec3
{
    float x, y, z;
    vec3(float a = 0.0f) : x(a), y(a), z(a) {}
    vec3(float a, float b, float c) : x(a), y(b), z(c) {}
};
struct vec4
{
    float x, y, z, w;
    vec4(float a = 0.0f) : x(a), y(a), z(a), w(a) {}
    vec4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
};
inline vec3 operator+(vec3 a, vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline vec3 operator-(vec3 a, vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline vec3 operator*(vec3 a, vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline vec3 operator*(vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline vec3 operator*(float s, vec3 a) { return a * s; }
inline vec3 operator/(vec3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
inline float sqrt(float a) { return std::sqrt(a); }
inline float exp(float a) { return std::exp(a); }
inline vec3 exp(vec3 a) { return {std::exp(a.x), std::exp(a.y), std::exp(a.z)}; }
inline float abs(float a) { return std::fabs(a); }
inline float max(float a, float b) { return std::max(a, b); }
inline float min(float a, float b) { return std::min(a, b); }
inline float clamp(float a, float lo, float hi) { return std::min(std::max(a, lo), hi); }
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline vec3 mix(vec3 a, vec3 b, float t) { return a + (b - a) * t; }
inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float floor(float a) { return std::floor(a); }
inline vec3 floor(vec3 a) { return {std::floor(a.x), std::floor(a.y), std::floor(a.z)}; }
inline float fract(float a) { return a - std::floor(a); }
inline float sin(float a) { return std::sin(a); }
inline float cos(float a) { return std::cos(a); }
inline float atan(float y, float x) { return std::atan2(y, x); }
inline float pow(float a, float b) { return std::pow(a, b); }
inline float smoothstep(float a, float b, float x) { const float t = clamp((x - a) / (b - a), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t); }
inline float length(vec3 a) { return std::sqrt(dot(a, a)); }
inline vec3 normalize(vec3 a) { return a / length(a); }
#include "../../external/PS2Recomp/ps2xRuntime/src/lib/native/shaders/native_sky_model.h"
} // namespace skymodel
