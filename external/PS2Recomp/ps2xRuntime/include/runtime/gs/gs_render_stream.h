#pragma once
// Issue 135 step 7: the render stream. A GS backend in front of the renderer that hands every call that draws or
// changes VRAM to a render thread, in order, and returns at once; nothing is held back (unlike the frame queue,
// gs_frame_queue.h). A call that needs an answer or a finished picture (pictures, reads, resets, save states,
// settings) first waits until everything handed over is drawn, then runs as without the stream: every picture and
// read sees exactly the calls before it. SubmitNative answers "taken"; a draw the renderer refuses is drawn from its
// triangles on the render thread, as the GS front end does with the answer.
// On by default (owner 2026-12-17); PS2X_RENDER_THREAD=0 turns it off. Not with the frame queue.
#include "runtime/gs/gs_backend.h"

#include <memory>
#include <string>

bool renderStreamWanted();   // not PS2X_RENDER_THREAD=0
std::unique_ptr<GSRasterBackend> makeRenderStreamBackend(std::unique_ptr<GSRasterBackend> inner);
// DW5XL-DEBUG: one "[render:stream] ..." line for the second since the last call (PS2X_STATS); empty without a stream
std::string renderStreamReport();
