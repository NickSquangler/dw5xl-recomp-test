// SPDX-License-Identifier: GPL-3.0-only
#pragma once
// DW5XL fork, issue 103 step 4 (second half): the 2D layer's switch and counters (gs_ui_layer.h), without the GPU
// headers, for the stats lines and tools.
#include <cstdint>

namespace ps2x::gs
{
// 0 off; 1 on (the window shows the 3D picture with the layer over it); 2 on, the 3D picture without the layer
// (DW5XL-DEBUG: shows what the layer separates). PS2X_UI_LAYER, or set by tests.
int uiLayerMode();
void setUiLayerMode(int mode);

// DW5XL-DEBUG: totals since the start, all layers ([native:ui], gsrender's "ui layer:")
struct UiLayerTotals
{
    uint64_t starts = 0, layerDraws = 0, endsBy3D = 0, ends = 0;   // layers started, draws in them, ended by 3D drawn
                                                                   // after them (started again later), by a clear
    uint64_t groups = 0, drawCalls = 0;                           // groups with layer draws, the layer pass's draw calls
    uint64_t composites = 0, notComposited = 0, shown = 0;        // composites made, copies that could not be, shown
};
UiLayerTotals uiLayerTotals();
} // namespace ps2x::gs
