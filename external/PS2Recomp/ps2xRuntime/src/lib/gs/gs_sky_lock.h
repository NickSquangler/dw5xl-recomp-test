#pragma once
// Issue 144 step 1: one sky per battle. Plain C++ (no GPU, no renderer types) so CTest sky_v2 checks it.
//
// A battle starts when the game sets its cameras up (the battle counter changes, FUN_001A2010 US via DRAW DISTANCE's
// hook) with another stage or another light than the fixed one (the pause menu's map sets them up too), or the stage
// changes. Without a battle counter (0: the hook is not installed, replays) a battle starts at the
// first sky or after 120 fields without one, as issue 117 did.
// The mood (light colour 3, ambient 3, fog colour 3, fog known 1) follows the game for the battle's first 60 fields
// and is then fixed for the whole battle: later changes of the game's light (Musou, events) do not reach the sky.
// A fog colour that becomes known only later (its clear comes before the sky's draw) is taken once.
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ps2x::native
{
struct SkyLock
{
    static constexpr uint64_t kSettleFields = 60;
    static constexpr uint64_t kGapFields = 120;

    bool have = false;
    bool frozen = false;      // the mood is fixed (the look may be decided)
    uint32_t battle = 0;      // the battle counter the lock started with
    int stage = -1;
    uint64_t start = 0, last = 0;
    float mood[10] = {};
    uint64_t battles = 0;     // battles started
    uint64_t ignored = 0;     // frames since the freeze whose game light differed from the fixed mood
    uint64_t lateFog = 0;     // fog colours taken after the freeze
    uint64_t kept = 0;        // camera set-ups taken as the same battle (pause menu)

    static bool differs(const float *a, const float *b)
    {
        for (int k = 0; k < 10; ++k)
            if (std::fabs(a[k] - b[k]) > 0.02f) return true;
        return false;
    }

    // One sky draw: the field, the battle counter, the stage (-1 unknown), the game's mood this frame.
    // Returns true when a new battle starts with this call.
    bool update(uint64_t field, uint32_t battleCounter, int stageNow, const float *in)
    {
        const bool gap = !have || field < last || field - last > kGapFields;
        const bool stageChanged = stageNow >= 0 && stage >= 0 && stageNow != stage;
        bool setUp = battleCounter != 0 && battleCounter != battle;
        // The pause menu's map sets the cameras up too (seen 2026-12-18, out/144/run2.log): a set-up on the same stage
        // whose light is the fixed mood's is the same battle going on (a new battle there would get the same sky anyway).
        if (setUp && have && frozen && !stageChanged && !differs(in, mood))
        {
            battle = battleCounter;
            ++kept;
            setUp = false;
        }
        const bool fresh = !have || (battleCounter != 0 ? setUp : gap) || stageChanged;
        last = field;
        if (fresh)
        {
            have = true; frozen = false; battle = battleCounter; stage = stageNow; start = field;
            std::memcpy(mood, in, sizeof(mood));
            ++battles;
            return true;
        }
        if (stage < 0 && stageNow >= 0) stage = stageNow;
        if (!frozen)
        {
            std::memcpy(mood, in, sizeof(mood));
            if (field - start >= kSettleFields) frozen = true;
            return false;
        }
        if (mood[9] < 0.5f && in[9] > 0.5f)
        {
            for (int k = 6; k < 10; ++k) mood[k] = in[k];
            ++lateFog;
        }
        if (differs(in, mood)) ++ignored;
        return false;
    }
};
} // namespace ps2x::native
