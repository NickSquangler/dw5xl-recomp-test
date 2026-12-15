// Placeholder for the recompiled game's function table (the generated code defines the real one). Test programs and
// tools that link ps2_runtime without the game need it: the Windows linker keeps the runtime code that refers to it,
// where the Linux linker may drop it (CI, 2026-12-15).
#include "ps2_runtime.h"

extern const uint32_t g_ps2RecompiledFunctionTableBase = 0x1000;
extern const uint32_t g_ps2RecompiledFunctionTableEnd = 0x1004;
extern const uint32_t g_ps2RecompiledFunctionTableSlotCount = 1;
PS2Runtime::RecompiledFunction g_ps2RecompiledFunctionTable[] = {nullptr};
