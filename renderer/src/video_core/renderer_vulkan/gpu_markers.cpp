// SPDX-License-Identifier: GPL-2.0-or-later

#include "video_core/renderer_vulkan/gpu_markers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <fmt/format.h>
#include "common/logging/log.h"
#include "shader_recompiler/info.h"
#include "video_core/renderer_vulkan/vk_instance.h"

namespace Vulkan::GpuMarkers {

bool g_on = false;

namespace {

// DIAG-SGT-473: the last 131072 draws and dispatches: at GT7's ~20,000 a second, about 6 s, more
// than the watchdog's first warning needs (5 s after the GPU stopped). 1 MiB of GPU-written
// markers, 12 MiB of what each one was.
constexpr u32 SlotCount = 1u << 17;
constexpr u32 ProgramCount = 5; // a draw's stages in GetStages() order; a dispatch uses the first

struct Desc {
    Kind kind{};
    u64 frame{}, key{}, detail{};
    std::array<u64, ProgramCount> programs{};
};
struct Entry {
    std::atomic<u32> id{};
    Desc d;
};

std::unique_ptr<Entry[]> g_entries;
std::atomic<u32> g_sequence{};
vk::Buffer g_buffer{};
vk::DeviceMemory g_memory{};
const volatile u32* g_markers{}; // two words a slot: the id at its start, the id at its end
std::atomic<u32> g_stall_reports{}; // each stall's first warning, the first 8 stalls
std::atomic_flag g_lost_reported = ATOMIC_FLAG_INIT;

std::string Describe(u32 id, const Desc& e) {
    static constexpr const char* draw_stages[ProgramCount] = {"fs", "hs", "ds", "vs", "gs"};
    std::string text;
    switch (e.kind) {
    case Kind::Draw:
        text = fmt::format("#{} frame {} draw, pipeline {:#018x}, {} indices x {} instances", id,
                           e.frame, e.key, u32(e.detail), u32(e.detail >> 32));
        for (u32 i = 0; i < ProgramCount; ++i) {
            if (e.programs[i]) text += fmt::format(", {} {:#x}", draw_stages[i], e.programs[i]);
        }
        break;
    case Kind::Dispatch:
    case Kind::DispatchIndirect:
        text = fmt::format("#{} frame {} {}, cs {:#x}", id, e.frame,
                           e.kind == Kind::Dispatch ? "dispatch" : "indirect dispatch",
                           e.programs[0]);
        if (e.kind == Kind::Dispatch) {
            text += fmt::format(", {}x{}x{} groups", e.detail & 0x1fffff, (e.detail >> 21) & 0x1fffff,
                                e.detail >> 42);
        }
        break;
    default:
        text = fmt::format("#{} (unknown kind)", id);
        break;
    }
    return text;
}

// A copy of a slot's description, if it still holds `id` (the recorders may be overwriting it).
bool Read(u32 id, Desc& out) {
    const Entry& e = g_entries[id % SlotCount];
    if (e.id.load(std::memory_order_acquire) != id) return false;
    out = e.d;
    return e.id.load(std::memory_order_acquire) == id;
}

} // namespace

// 1 = on; 2 = on, with one report 60 s after start, to check the markers on a working GPU.
static int Mode() {
    static const int mode = [] {
        const char* env = std::getenv("SHADGT_GPU_MARKERS");
        return env && (env[0] == '1' || env[0] == '2') && env[1] == '\0' ? env[0] - '0' : 0;
    }();
    return mode;
}

bool Requested() {
    return Mode() != 0;
}

void Tick() {
    static u32 seconds = 0;
    static bool done = false;
    if (!g_on || Mode() != 2 || done || ++seconds < 60) return;
    done = true;
    Report(false, "self-test, 60 s after start (most should have finished)");
}

void Setup(const Instance& instance, bool coherent) {
    const vk::Device device = instance.GetDevice();
    const vk::DeviceSize size = vk::DeviceSize{SlotCount} * 2 * sizeof(u32);
    auto [buffer_result, buffer] = device.createBuffer(vk::BufferCreateInfo{
        .size = size,
        .usage = vk::BufferUsageFlagBits::eTransferDst,
        .sharingMode = vk::SharingMode::eExclusive,
    });
    if (buffer_result != vk::Result::eSuccess) {
        LOG_ERROR(Render_Vulkan, "DIAG-SGT-473: GPU markers off: no buffer ({})",
                  vk::to_string(buffer_result));
        return;
    }
    const auto requirements = device.getBufferMemoryRequirements(buffer);
    const auto memory = instance.GetPhysicalDevice().getMemoryProperties();
    using F = vk::MemoryPropertyFlagBits;
    const vk::MemoryPropertyFlags host = F::eHostVisible | F::eHostCoherent;
    const vk::MemoryPropertyFlags uncached = F::eDeviceCoherentAMD | F::eDeviceUncachedAMD;
    // Best first: host memory the GPU writes past its caches, then any host-coherent memory
    // outside video memory, then any host-coherent memory.
    u32 type = ~0u;
    int best = -1;
    for (u32 i = 0; i < memory.memoryTypeCount; ++i) {
        if (!(requirements.memoryTypeBits & (1u << i))) continue;
        const auto flags = memory.memoryTypes[i].propertyFlags;
        if ((flags & host) != host) continue;
        const bool is_uncached = (flags & uncached) == uncached;
        if (is_uncached && !coherent) continue;
        const int score = (is_uncached ? 2 : 0) + (flags & F::eDeviceLocal ? 0 : 1);
        if (score > best) {
            best = score;
            type = i;
        }
    }
    if (type == ~0u) {
        device.destroyBuffer(buffer);
        LOG_ERROR(Render_Vulkan, "DIAG-SGT-473: GPU markers off: no host-coherent memory type");
        return;
    }
    auto [memory_result, device_memory] = device.allocateMemory(vk::MemoryAllocateInfo{
        .allocationSize = requirements.size,
        .memoryTypeIndex = type,
    });
    if (memory_result != vk::Result::eSuccess) {
        device.destroyBuffer(buffer);
        LOG_ERROR(Render_Vulkan, "DIAG-SGT-473: GPU markers off: no memory ({})",
                  vk::to_string(memory_result));
        return;
    }
    void* mapped = nullptr;
    if (device.bindBufferMemory(buffer, device_memory, 0) != vk::Result::eSuccess ||
        device.mapMemory(device_memory, 0, VK_WHOLE_SIZE, {}, &mapped) != vk::Result::eSuccess ||
        !mapped) {
        device.destroyBuffer(buffer);
        device.freeMemory(device_memory);
        LOG_ERROR(Render_Vulkan, "DIAG-SGT-473: GPU markers off: the buffer could not be mapped");
        return;
    }
    std::memset(mapped, 0, size);
    g_entries = std::make_unique<Entry[]>(SlotCount);
    g_buffer = buffer;
    g_memory = device_memory;
    g_markers = static_cast<const volatile u32*>(mapped);
    g_on = true;
    const auto flags = memory.memoryTypes[type].propertyFlags;
    LOG_WARNING(Render_Vulkan,
                "DIAG-SGT-473: GPU markers on: each draw and dispatch writes one before and one "
                "after it (memory type {}{}{})",
                type, (flags & uncached) == uncached ? ", written past the GPU's caches" : "",
                flags & F::eDeviceLocal ? ", in video memory" : "");
}

u32 Begin(CmdBuf cmd, Kind kind, u64 frame, u64 pipeline_key,
          std::span<const Shader::Info* const> programs, u64 detail) {
    u32 id = g_sequence.fetch_add(1, std::memory_order_relaxed) + 1;
    if (id == 0) id = g_sequence.fetch_add(1, std::memory_order_relaxed) + 1; // 0 means none
    Entry& e = g_entries[id % SlotCount];
    e.id.store(0, std::memory_order_release);
    e.d.kind = kind;
    e.d.frame = frame;
    e.d.key = pipeline_key;
    e.d.detail = detail;
    for (u32 i = 0; i < ProgramCount; ++i) {
        e.d.programs[i] = i < programs.size() && programs[i] ? programs[i]->pgm_hash : 0;
    }
    e.id.store(id, std::memory_order_release);
    const vk::Buffer buffer = g_buffer;
    const vk::DeviceSize offset = vk::DeviceSize{id % SlotCount} * 2 * sizeof(u32);
    cmd.Invoke([buffer, offset, id](vk::CommandBuffer c) {
        c.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eTopOfPipe, buffer, offset, id);
    });
    return id;
}

void End(CmdBuf cmd, u32 id) {
    if (id == 0) return;
    const vk::Buffer buffer = g_buffer;
    const vk::DeviceSize offset = vk::DeviceSize{id % SlotCount} * 2 * sizeof(u32) + sizeof(u32);
    cmd.Invoke([buffer, offset, id](vk::CommandBuffer c) {
        c.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eBottomOfPipe, buffer, offset, id);
    });
}

void Report(bool device_lost, const char* note) {
    if (!g_on) return;
    if (!note && (device_lost ? g_lost_reported.test_and_set() : g_stall_reports.fetch_add(1) >= 8)) {
        return;
    }
    const char* why = note ? note : device_lost ? "the device was lost" : "the GPU has stalled for 5 s";
    const u32 newest = g_sequence.load(std::memory_order_acquire);
    const u32 span = std::min(newest, SlotCount - 1);
    struct Started {
        u32 id;
        Desc entry;
    };
    std::vector<Started> unfinished;
    u32 unfinished_count = 0, not_started = 0, last_finished = 0;
    Desc last_finished_entry{};
    for (u32 back = 0; back < span; ++back) {
        const u32 id = newest - back;
        const u32 slot = id % SlotCount;
        const u32 began = g_markers[slot * 2], ended = g_markers[slot * 2 + 1];
        if (ended == id) {
            if (!last_finished) {
                last_finished = id;
                if (!Read(id, last_finished_entry)) last_finished_entry.kind = Kind{};
            }
            continue;
        }
        if (began != id) {
            if (!last_finished) ++not_started;
            continue;
        }
        ++unfinished_count;
        Started started{.id = id};
        if (Read(id, started.entry)) unfinished.push_back(started);
    }
    LOG_CRITICAL(Render_Vulkan,
                 "DIAG-SGT-473: {}: of the last {} draws and dispatches recorded, the GPU started "
                 "{} without finishing them; {} recorded after the last one it finished were not "
                 "started (or not submitted)",
                 why, span, unfinished_count, not_started);
    // Oldest first: the oldest one the GPU started and never finished is the likeliest to hold
    // the rest up (later ones may only be waiting for it).
    std::ranges::sort(unfinished, {}, &Started::id);
    constexpr size_t Shown = 24;
    for (size_t i = 0; i < unfinished.size() && i < Shown; ++i) {
        LOG_CRITICAL(Render_Vulkan, "DIAG-SGT-473:   started, not finished: {}",
                     Describe(unfinished[i].id, unfinished[i].entry));
    }
    if (unfinished.size() > Shown) {
        LOG_CRITICAL(Render_Vulkan, "DIAG-SGT-473:   ... and {} more started, not finished",
                     unfinished.size() - Shown);
    }
    if (last_finished) {
        LOG_CRITICAL(Render_Vulkan, "DIAG-SGT-473:   last finished: {}",
                     last_finished_entry.kind != Kind{} ? Describe(last_finished, last_finished_entry)
                                                        : fmt::format("#{}", last_finished));
    } else {
        LOG_CRITICAL(Render_Vulkan, "DIAG-SGT-473:   none of them finished");
    }
}

} // namespace Vulkan::GpuMarkers
