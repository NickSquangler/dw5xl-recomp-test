#pragma once
// Issue 101 M4 (owner chose option (a), 2026-12-15): DRAW DISTANCE. The game itself draws its near layer farther
// (dw5xl_draw_distance.cpp): PC SETTINGS -> GRAPHICS -> DRAW DISTANCE, dw5xl.ini draw_distance = ps2 | far
// (default ps2: the game's own values, untouched). Safe from any thread.
#include <cstdint>

namespace dw5xl::drawdistance {
bool far();
void setFar(bool on, bool save = true);   // saved to dw5xl.ini unless save is false (tests)

// The near layer's fog of one stage (the game's per-stage table: fog near, fog far; the camera's far plane is
// fog far + 1000). FAR doubles both: 7000/8000 -> 14000/16000 (far plane 17000), 5000/8000 -> 10000/16000. The fade
// between them stays (it hides where objects stop).
struct FogRow { float nearDistance = 0, farDistance = 0; };
FogRow farRow(FogRow ps2);
// The stage objects' detail switch distances (gp-0x79F8 normal objects, gp-0x79FC flagged ones; single player
// 3000 and 7000): FAR doubles them.
constexpr float kPs2Detail = 3000.0f, kPs2DetailFlagged = 7000.0f;
constexpr float kFarDetail = 6000.0f, kFarDetailFlagged = 14000.0f;

// Characters (M4 step 3): the bodies (soldiers, officers, horses) the game draws for a camera, its chooser's budget
// (single player 44, or 34 on two stages and a type-8 mount). FAR doubles it, at most every slot (128 characters
// and 40 horses).
constexpr uint32_t kMaxBodies = 168u;
uint32_t farBudget(uint32_t ps2);

// Stage objects' cull margin (issue 123 step 5, owner 2026-12-16: "part of far, at 15%"): the game culls stage
// objects (buildings, walls, trees, fences, props) by clipping their box's 8 corners against a copy of the picture's
// projection (VU0 vf1-vf4) in FUN_0019BCF0 (US) and drops the object when every corner is outside one plane. FAR
// widens that test only, by kObjectMargin per side (x and y; near and far unchanged), so objects about to come into
// the picture are sent a few frames early (cached, casting shadows, textures loaded). The picture's own matrices and
// the characters' test are untouched.
constexpr float kObjectMargin = 0.15f;
// the clip flags the test leaves in v0 (8 corners, 6 bits each: +x -x +y -y +z -z): true = the object is dropped
bool clipCulled(uint64_t flags);

// The guard: the game builds each frame's display list in one of two fixed buffers (0x70800 bytes each, no bounds
// check; one past the other, the second ends at the lists' own control words). A frame's use is known when the game
// switches lists. FAR starts only after a frame drawn with the game's values used at most kEngage of a buffer, and
// stops for the rest of the battle (until the game sets up its cameras again) as soon as a frame drawn farther used
// more than kBackOff. A use larger than the buffer (impossible unless it overflowed) also stops it.
constexpr uint32_t kListCapacity = 0x70800u;
class Guard
{
public:
    static constexpr double kEngage = 0.50, kBackOff = 0.75;
    // one finished frame: its list's bytes, and whether it was drawn with the far values
    void frameEnd(uint32_t usedBytes, bool drawnFar);
    bool allowFar() const;
    void newBattle();                       // the cameras were set up again: measured anew, the back-off forgotten
    bool backedOff() const { return m_backedOff; }
    uint64_t backOffs() const { return m_backOffs; }
private:
    bool m_measured = false, m_lowEnough = false, m_backedOff = false;
    uint64_t m_backOffs = 0;
};
}
