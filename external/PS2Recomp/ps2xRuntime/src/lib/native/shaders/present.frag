#version 450
#extension GL_GOOGLE_include_directive : require
// Issue 101 A3.2: the window's picture, sampled (nearest at 1x, linear when it is scaled).
// Issue 148 M3: on an HDR (scRGB) window the picture is shown in linear light at paper white, and the overlays
// (ImGui: PC SETTINGS, the F1 panel, the FPS text), drawn into their own picture, are laid over it at paper white.
layout(set = 0, binding = 0) uniform sampler2D u_picture;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;
layout(push_constant) uniform Registers
{
    vec2 uv_scale;
    uint mode;     // 0 as it is (SDR); 1 display colours on scRGB; 2 linear light on scRGB; 3 overlay on scRGB;
                   // 4 linear light on an SDR window (encoded, clamped)
    float paper;   // paper white in scRGB units (1.0 = 80 nits)
} registers;
#include "native_color.h"
void main()
{
    vec4 c = texture(u_picture, v_uv);
    if (registers.mode == 1u)
        c.rgb = srgb_decode(clamp(c.rgb, 0.0, 1.0)) * registers.paper;
    else if (registers.mode == 2u)
        c.rgb = max(c.rgb, vec3(0.0)) * registers.paper;
    else if (registers.mode == 3u)
    {
        // ImGui's picture: colours over transparent black (premultiplied by its alpha)
        const vec3 straight = c.a > 1e-4 ? clamp(c.rgb / c.a, 0.0, 1.0) : vec3(0.0);
        o_color = vec4(srgb_decode(straight) * registers.paper * c.a, c.a);
        return;
    }
    else if (registers.mode == 4u)
        c.rgb = srgb_encode(clamp(c.rgb, 0.0, 1.0));
    o_color = vec4(c.rgb, 1.0);
}
