#pragma once
// DW5XL-DEBUG issue 103 (A4): wraps a Granite context's pipeline-create calls so every pipeline built during play
// is counted and timed (runtime/gs/vulkan_pipeline_stats.h). Granite has no hook of its own; its devices call the
// context's device table, so the wrapper goes into that table (once per context, before a device uses it).
#include "context.hpp"

namespace ps2x::vkpipe
{
// Idempotent; call right after the context is made (a window device on the same context shares its table).
void install(Vulkan::Context &context);
// For ImGui's own function loader: the create call it gets counts as Source::Overlay.
PFN_vkVoidFunction wrapOverlayCreateGraphicsPipelines(PFN_vkVoidFunction original);
}
