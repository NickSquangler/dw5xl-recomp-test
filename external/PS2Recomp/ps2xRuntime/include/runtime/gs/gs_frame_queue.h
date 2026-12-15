#pragma once
// Issue 103 step 1: the frame queue. A GS backend in front of the renderer that holds a game frame's GS work (draws,
// native batches, transfers, palette loads) until the game's frame record (EndGameFrame) arrives, then hands the
// renderer the whole frame: first BeginCollectedFrame with the record and the frame's native batches (its 3D meshes:
// this frame's shadow casters, the camera), then every call in its order, then EndCollectedFrame.
//
// It collects only after a frame record was seen (battles with NEW RENDERER on); elsewhere every call goes straight
// through, as before. What must see the frame's work at once ends a collection early ("split"): a read of VRAM
// (read-back, snapshot, save state), a reset, settings changes. When several fields pass without a record (another
// screen), it stops collecting until the next record.
// Issue 103 Addendum A1 option 1 (RT64-style): pictures (Present, PresentInto, SubmitFieldScanout, Sync(Presentation))
// pass straight through and show what the renderer has drawn, so while a frame is collected the window keeps the last
// finished picture (one game frame of delay); a held frame is drawn on the queue's render thread (`renderThread`), one
// frame drawn while the next is collected; a picture waits only for a handed-over frame's writes to the pages it shows.
// Off by default (2026-12-15: the first version halved the pictures shown); PS2X_FRAME_QUEUE=1 turns it on,
// PS2X_FRAME_QUEUE_THREAD=0 draws held frames on the thread that sends the record instead (comparisons, tests).
#include "runtime/gs/gs_backend.h"

#include <memory>

bool frameQueueWanted();         // PS2X_FRAME_QUEUE=1
bool frameQueueThreadWanted();   // not PS2X_FRAME_QUEUE_THREAD=0
std::unique_ptr<GSRasterBackend> makeFrameQueueBackend(std::unique_ptr<GSRasterBackend> inner,
                                                       bool renderThread = frameQueueThreadWanted());
