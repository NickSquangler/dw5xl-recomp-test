// Issue 115: see dw5xl_camera_orbit.h.
#include "dw5xl_camera_orbit.h"

#include "runtime/ps2_settings.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <string>

namespace dw5xl::camera {
namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeadZone = 0.2f;
constexpr float kMinElevation = 5.0f * kPi / 180.0f, kMaxElevation = 80.0f * kPi / 180.0f;
std::mutex g_mutex;
Settings g_settings;
} // namespace

float deadZone(float value)
{
    const float a = std::fabs(value);
    if (!(a > kDeadZone)) return 0.0f;
    return std::copysign(std::min(1.0f, (a - kDeadZone) / (1.0f - kDeadZone)), value);
}

bool orbit(float eye[3], const float target[3], float yaw, float &pitch, float angles[2])
{
    if (yaw == 0.0f && pitch == 0.0f) return false;
    float ox = eye[0] - target[0], oy = eye[1] - target[1], oz = eye[2] - target[2];
    const float distance = std::sqrt(ox * ox + oy * oy + oz * oz);
    if (!(distance > 1e-3f)) return false;
    // around the vertical axis
    const float c = std::cos(yaw), s = std::sin(yaw);
    const float rx = ox * c + oz * s, rz = -ox * s + oz * c;
    ox = rx; oz = rz;
    // elevation: the eye's angle above (or below, by the sign of y) the target, kept on its side
    float horizontal = std::sqrt(ox * ox + oz * oz);
    const float side = oy < 0.0f ? -1.0f : 1.0f;
    const float gameElevation = std::atan2(std::fabs(oy), horizontal);
    const float elevation = std::clamp(gameElevation - pitch, std::min(kMinElevation, gameElevation),
                                       std::max(kMaxElevation, gameElevation));
    pitch = gameElevation - elevation;
    const float h = distance * std::cos(elevation);
    if (horizontal > 1e-6f) { ox *= h / horizontal; oz *= h / horizontal; }
    else { ox = 0.0f; oz = h; }
    oy = side * distance * std::sin(elevation);
    eye[0] = target[0] + ox; eye[1] = target[1] + oy; eye[2] = target[2] + oz;
    // as the game's look-at function, from d = target - eye
    const float dx = -ox, dy = -oy, dz = -oz;
    angles[0] = -std::atan2(dy, std::sqrt(dx * dx + dz * dz));
    angles[1] = std::atan2(dx, dz);
    return true;
}

void Offset::step(float dyaw, float dpitch)
{
    yaw = std::remainder(yaw + dyaw, 2.0f * kPi);
    pitch += dpitch;
}

void Free::update(bool driven, float gameAz, float gameElev, float dyaw, float dpitch, bool l1, float seconds)
{
    if (!active || driven) {
        az = gameAz; elev = gameElev; easeLeft = 0.0f;
        active = !driven;
        return;
    }
    az = std::remainder(az + dyaw, 2.0f * kPi);
    // positive pitch tilts the view up: the eye goes down (as orbit)
    elev = std::clamp(elev - dpitch, std::min(kMinElevation, gameElev), std::max(kMaxElevation, gameElev));
    if (l1) easeLeft = kEaseSeconds;
    if (easeLeft > 0.0f) {
        const float share = std::clamp(seconds / easeLeft, 0.0f, 1.0f);
        az = std::remainder(az + std::remainder(gameAz - az, 2.0f * kPi) * share, 2.0f * kPi);
        elev += (gameElev - elev) * share;
        easeLeft = std::max(0.0f, easeLeft - seconds);
    }
}

float Free::yawOffset(float gameAz) const { return std::remainder(az - gameAz, 2.0f * kPi); }

void turn(const Settings &settings, float stickX, float stickY, float mouseYaw, float mousePitch, float seconds,
          float &yaw, float &pitch)
{
    yaw = pitch = 0.0f;
    if (!settings.enabled) return;
    const float rate = settings.degreesPerSecond * kPi / 180.0f * std::clamp(seconds, 0.0f, 0.1f);
    yaw = deadZone(stickX) * rate + mouseYaw;
    // the PS2 reports up as negative y: stick up tilts the view up (not inverted)
    pitch = -deadZone(stickY) * rate * 0.6f + mousePitch;
    if (settings.invertY) pitch = -pitch;
}

Settings settings()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_settings;
}

void setSettings(const Settings &s)
{
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_settings = s;
    }
    ps2x::settings::saveText("camera_stick", s.enabled ? "on" : "off");
    ps2x::settings::saveText("camera_invert_y", s.invertY ? "on" : "off");
    ps2x::settings::saveText("camera_speed", std::to_string(int(std::lround(s.degreesPerSecond))));
    ps2x::settings::saveText("camera_mode", s.free ? "free" : "follow");   // issue 124
}

void loadSettings()
{
    Settings s;
    std::string text;
    if (ps2x::settings::loadText("camera_stick", text)) s.enabled = text != "off";
    if (ps2x::settings::loadText("camera_invert_y", text)) s.invertY = text == "on";
    if (ps2x::settings::loadText("camera_mode", text)) s.free = text != "follow";   // issue 124
    if (ps2x::settings::loadText("camera_speed", text)) {
        const float v = std::strtof(text.c_str(), nullptr);
        if (v >= 10.0f && v <= 720.0f) s.degreesPerSecond = v;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    g_settings = s;
}

} // namespace dw5xl::camera
