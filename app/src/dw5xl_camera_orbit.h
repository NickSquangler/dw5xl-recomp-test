#pragma once
// Issue 115: the battle camera turned with the right stick or the mouse, as in modern action games.
//
// The game keeps each camera in a 0x100-byte block (US 0x471E20 + 0x100 * camera, PAL 0x473720): +0x30 the eye,
// +0x40 the point looked at, +0x20 pitch and +0x24 yaw (radians) worked out from them by its look-at function
// (FUN_00147120 US: pitch = -atan2(dy, sqrt(dx*dx + dz*dz)), yaw = atan2(dx, dz), d = target - eye). Before the game
// builds camera 0's matrices (kCamera, dw5xl_widescreen.cpp) the eye is turned around the target by this frame's
// input and the angles worked out again, so its view, culling and fog follow; nothing is touched without input.
namespace dw5xl::camera {

struct Settings {
    bool enabled = true;         // CAMERA STICK (dw5xl.ini camera_stick=on|off)
    bool invertY = false;        // INVERT Y (camera_invert_y=on|off)
    float degreesPerSecond = 120.0f;   // camera_speed
    bool free = true;            // issue 124: CAMERA FREE/FOLLOW (camera_mode=free|follow)
};

// The stick (-1..1 each way, +x right, +y down as the PS2 reports it) with a dead zone of 0.2, rescaled so that just
// past the dead zone is slow and full is 1.
float deadZone(float value);

// Turns `eye` around `target`: yaw radians about the vertical (y) axis, then `pitch` radians of elevation (positive:
// the view tilts up, so the eye goes down). The eye's elevation above the target stays between 5 and 80 degrees on
// the side it is on (the camera never goes under the ground or over the top): `pitch` is cut to what was applied, so
// a stored offset never builds up past the limit. Writes the game's pitch and yaw for the new eye. Returns false
// (nothing written) when both turns are 0 or eye and target meet.
bool orbit(float eye[3], const float target[3], float yaw, float &pitch, float angles[2]);

// The offset the stick and mouse build up (issue 115 step 1-2): kept until L1 (the game's own snap behind) clears
// it; `step` adds this frame's turn and wraps the yaw.
struct Offset {
    float yaw = 0.0f, pitch = 0.0f;
    void step(float dyaw, float dpitch);
    void clear() { yaw = pitch = 0.0f; }
};

// Issue 124: the free camera. It keeps its own direction around the player (azimuth: atan2(x, z) of eye - pivot;
// elevation: the eye's angle above the pivot), so the game's swing behind the running character no longer turns the
// view; only the stick and the mouse do. Each frame `update` takes the game's own direction (`gameAz`, `gameElev`)
// and this frame's turn; `yawOffset`/`pitchOffset` give what `orbit` must add to the game's eye to reach ours.
// While the game drives the camera itself (`driven`: cut scenes, the camera not on the player), the free camera
// follows the game's direction, so it goes on from there without a jump. L1 eases it to the game's direction
// (behind the character, the game's own snap) over kEaseSeconds.
struct Free {
    static constexpr float kEaseSeconds = 0.25f;
    bool active = false;
    float az = 0.0f, elev = 0.0f;
    float easeLeft = 0.0f;
    void update(bool driven, float gameAz, float gameElev, float dyaw, float dpitch, bool l1, float seconds);
    float yawOffset(float gameAz) const;
    float pitchOffset(float gameElev) const { return gameElev - elev; }
    void reset() { active = false; easeLeft = 0.0f; }
};

// This frame's turn from the stick and the mouse (radians, already scaled), for `seconds` since the last frame.
void turn(const Settings &settings, float stickX, float stickY, float mouseYaw, float mousePitch, float seconds,
          float &yaw, float &pitch);

Settings settings();
void setSettings(const Settings &settings);   // and saved to dw5xl.ini
void loadSettings();                          // from dw5xl.ini

} // namespace dw5xl::camera
