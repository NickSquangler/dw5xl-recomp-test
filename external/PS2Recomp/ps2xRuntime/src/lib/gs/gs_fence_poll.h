#pragma once
// Issue 128 step 3: asking whether a readback's copy has finished without waiting.
// Granite's FenceHolder::wait_timeout(0) takes the fence's mutex before its query; the window thread waits on the same
// fences for up to 20 ms holding that mutex (CollectFieldScanouts), so asking such a fence would wait for the window.
// While the window waits on a fence (VulkanGsScanoutState::windowWaitsOn, set and cleared under the device lock) it is
// not finished as far as the window could see: the GS worker takes it as not ready and collects it at a later picture.
namespace gsfence
{
template <class Fence>
bool finishedWithoutWaiting(Fence *fence, const void *windowWaitsOn)
{
    if (!fence || static_cast<const void *>(fence) == windowWaitsOn) return false;
    return fence->wait_timeout(0);
}
} // namespace gsfence
