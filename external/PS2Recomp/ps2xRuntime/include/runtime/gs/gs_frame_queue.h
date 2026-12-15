#pragma once
// Issue 103 step 1: the frame queue. A GS backend in front of the renderer that holds a game frame's GS work (draws,
// native batches, transfers, palette loads) until the game's frame record (EndGameFrame) arrives, then hands the
// renderer the whole frame: first BeginCollectedFrame with the record and the frame's native batches (its 3D meshes:
// this frame's shadow casters, the camera), then every call in its order, then EndCollectedFrame.
//
// It collects only after a frame record was seen (battles with NEW RENDERER on); elsewhere every call goes straight
// through, as before. What must see the frame's work at once ends a collection early ("split"): a read of VRAM
// (read-back, snapshot, save state), a reset, a picture shown from pages the queued work writes, settings changes.
// When several fields pass without a record (another screen), it stops collecting until the next record.
// Off by default (2026-12-15: it halved the pictures shown); PS2X_FRAME_QUEUE=1 turns it on.
#include "runtime/gs/gs_backend.h"

#include <memory>

std::unique_ptr<GSRasterBackend> makeFrameQueueBackend(std::unique_ptr<GSRasterBackend> inner);
bool frameQueueWanted();   // PS2X_FRAME_QUEUE=1
