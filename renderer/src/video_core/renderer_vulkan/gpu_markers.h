// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <span>
#include "common/types.h"
#include "video_core/renderer_vulkan/vk_command_stream.h"

namespace Shader {
struct Info;
}

namespace Vulkan {
class Instance;
}

// DIAG-SGT-473: SHADGT_GPU_MARKERS=1 has the GPU write a marker before and after each draw and
// compute dispatch the native renderer records (VK_AMD_buffer_marker, which AMD's and NVIDIA's
// drivers both have). When the GPU stops finishing its work (RyGT #289: a shader that runs for
// seconds or never ends), the report names the draws and dispatches the GPU started and did not
// finish, with their programs and pipeline key, at the present watchdog's first warning and again
// when the device is lost. DIAG-243's draw list (SHADGT_DEVICE_FAULT=1) only names what was
// recorded last, which need not be what the GPU was running, and has no dispatches.
//
// With the switch on, draws take the serial recording path (as with SHADGT_GPU_CHECKPOINTS): the
// race's parallel and batched paths are off, so every draw passes the markers. The GPU's timing
// changes, which may make a hang rarer. Not bracketed: GPU fills and copies that stand in for a
// dispatch, and the copies of a draw into GT7's HUD lists (the main list's markers enclose them).
//
// It is in every build, like DIAG-243, because the players who hit these hangs run Release: off,
// it costs one test of a flag set at start per draw and per dispatch.
namespace Vulkan::GpuMarkers {

/// Set once before any recording: the switch is on and the marker buffer is ready.
extern bool g_on;

inline bool On() noexcept {
    return g_on;
}

/// Before the device is made: whether SHADGT_GPU_MARKERS=1 asks for the markers.
bool Requested();

/// After the device is made, with VK_AMD_buffer_marker enabled (`coherent`: the AMD
/// device-coherent memory feature too, so the GPU's writes do not wait in its caches).
void Setup(const Instance& instance, bool coherent);

enum class Kind : u8 { Draw = 1, Dispatch = 2, DispatchIndirect = 3 };

/// The work's marker before it starts (top of the pipe); returns the work's number for End.
/// `programs`: the stages' shader infos (null entries are skipped).
u32 Begin(CmdBuf cmd, Kind kind, u64 frame, u64 pipeline_key,
          std::span<const Shader::Info* const> programs, u64 detail);

/// The work's marker once it has finished (bottom of the pipe).
void End(CmdBuf cmd, u32 id);

/// Logs the work the GPU started and has not finished, and the last it finished: at the present
/// watchdog's first 5 s warning of each stall (the first 8), once when the device is lost.
/// `note`, if given, names the moment and skips those limits. Reads only host memory.
void Report(bool device_lost, const char* note = nullptr);

/// The present watchdog's tick, once a second: with SHADGT_GPU_MARKERS=2, one report 60 s after
/// start, so a player can check the markers work on their GPU.
void Tick();

} // namespace Vulkan::GpuMarkers
