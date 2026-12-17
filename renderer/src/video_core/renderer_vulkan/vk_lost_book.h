// SPDX-FileCopyrightText: Copyright 2026 shadGT
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
#include <fmt/format.h>
#include "common/logging/log.h"
#include "common/types.h"
#include "ryty_gpu/native/descriptor_dead_handles.h"
#include "video_core/renderer_vulkan/vk_common.h"

// FEAT-SGT-079 (free15): what the last submits held, printed once after a lost device. The
// sequencer notes each list it replays and seals a summary at each queue submit (the merged
// submits and the splits); counts noted elsewhere are added to the submit open when they were
// noted. On at a configured FREE of 2 or 3 (SHADGT_RECORDER_B_LOST_BOOK=0 off); counters and a
// few stores per list, no waits. The submit that reports the loss is not the one that faulted:
// every submit still in flight is a candidate, so the last Ring are kept, each with the GPU tick
// known done when it was sealed.
// SHADGT_LOST_CHECKPOINTS=1 (opt-in, any level; VK_NV_device_diagnostic_checkpoints): a checkpoint
// before and after each list the sequencer replays, read back from the queue after the loss.
namespace Vulkan::LostBook {

enum Count : u32 {
    ClearPendingLate, ///< a clear-pending (stencil plane or HUD layer) decided by a lower job after a higher one
    PassOnLate,       ///< a pass begin or rewrite that took a clear-pending decided out of order
    Lists,           ///< lists replayed by the sequencer
    Whole,           ///< of them wholly before the last job run
    Overlap,         ///< holding the last job run
    Raised,          ///< run at a key above their first job (published below their owner's last key)
    Hud,             ///< HUD lists (run after later jobs by design)
    ClosedRun,       ///< picked as a closed run's lone list
    ShortPick,       ///< taken while the other owner's mark was short
    ByMark,          ///< a lone list of an open run, by the other owner's mark
    ClearSets,       ///< fast clears set by the sequencer (marker met)
    ClearSetsNoRing, ///< fast clears set with no owner's ring (arrival order)
    PassClear,       ///< pass begins decided at replay: some attachment cleared
    PassLoad,        ///< pass begins decided at replay: all loaded
    Unmaps,          ///< direct-memory pages unmapped (their table entries set to 0)
    Rebinds,         ///< draws bound again under `mutex` (free8's count)
    NullUniformBuf,  ///< null descriptors noted at record, by type
    NullStorageBuf,
    NullSampled,
    NullStorageImage,
    NullUniformTexel,
    NullStorageTexel,
    NullOther,
    Requests,        ///< downstream requests run by the sequencer
    RequestWaits,    ///< of them after a 50 ms mark wait
    CountN,
};
inline constexpr const char* kCount[CountN] = {
    "CLEAR-PENDING OUT OF ORDER", "TOOK AN OUT-OF-ORDER CLEAR-PENDING", "lists", "wholly before", "holding the last job", "raised key", "HUD", "closed run", "mark short",
    "by mark", "clears set", "clears set with no ring", "pass begins clear", "pass begins load",
    "pages unmapped", "re-binds", "null uniform buffer", "null storage buffer", "null sampled image",
    "null storage image", "null uniform texel", "null storage texel", "null other", "requests",
    "request mark waits"};

struct ListNote {
    u64 first = 0, last = 0, key = 0;
    u32 info = 0; ///< owner << 24 | tags << 8 | how picked; tags: 1 whole, 2 overlap, 4 raised, 8 HUD, 16 closed run, 32 mark short
};
struct Submit {
    u64 serial = 0, tick = 0, gpu_done = 0, job_lo = 0, job_hi = 0;
    u32 owners = 0, level = 0, split = 0, notes = 0;
    u32 switched = 0;              ///< FEAT-SGT-079 (free18): its level differs from the submit before
    u64 compiled_from = 0, compiled_to = 0; ///< free18: pipelines compiled since the submit before (NoteCompiled)
    std::array<u64, CountN> n{};
    std::array<ListNote, 8> list{};
    /// FEAT-SGT-079 (free35, SHADGT_STALL_BOOK=1): the semaphores it waits on and signals, with their values.
    u32 waits = 0, signals = 0;
    std::array<u64, 4> wait_sem{}, wait_val{}, signal_sem{}, signal_val{};
};
inline constexpr u32 Ring = 64; ///< FEAT-SGT-079 (free35): 64 kept (the stall book's reach); Dump prints DumpShown
inline constexpr u32 DumpShown = 16;

inline std::atomic<bool> on{false};
inline std::array<std::atomic<u64>, CountN> pending{}; ///< added by any thread, taken at a seal
// The sequencer's (one thread at a time: the command thread, or the thread that submits).
inline Submit current{};
inline std::array<Submit, Ring> ring{};
inline std::atomic<u64> sealed{0};
inline u32 last_level = 0; ///< FEAT-SGT-079 (free18): the last non-zero level sealed

// FEAT-SGT-079 (free18): pipelines compiled (any thread), the last 64 kept; a submit keeps the range
// compiled since the one before.
inline std::array<std::atomic<u64>, 64> compiled{};
inline std::array<std::atomic<u8>, 64> compiled_compute{};
inline std::atomic<u64> compiled_n{0};
inline void NoteCompiled(u64 hash, bool compute) noexcept {
    if (!on.load(std::memory_order_relaxed)) return;
    const u64 at = compiled_n.load(std::memory_order_relaxed);
    compiled[at % compiled.size()].store(hash, std::memory_order_relaxed);
    compiled_compute[at % compiled.size()].store(compute ? 1 : 0, std::memory_order_relaxed);
    compiled_n.fetch_add(1, std::memory_order_release);
}

inline void Add(Count c, u64 n = 1) noexcept {
    if (on.load(std::memory_order_relaxed)) pending[c].fetch_add(n, std::memory_order_relaxed);
}

// Clear-pending decided out of order (NoteOrder's OrderClearPending, late) and the takes of such a
// key: a stencil plane's picture (guest address) or a HUD layer. Any thread.
struct LateEvent {
    std::atomic<u64> key{0}, job{0}, other{0};
    std::atomic<u32> kind{0}; ///< 1 decided late (other: the higher job that decided before), 2 taken
};
inline std::array<LateEvent, 16> late{};
inline std::atomic<u64> late_n{0};
inline std::array<std::atomic<u64>, 32> late_keys{};
inline std::atomic<u64> late_keys_n{0};
inline void NoteLateEvent(u32 kind, u64 key, u64 job, u64 other) noexcept {
    const u64 at = late_n.fetch_add(1, std::memory_order_relaxed);
    LateEvent& e = late[at % late.size()];
    e.key.store(key, std::memory_order_relaxed);
    e.job.store(job, std::memory_order_relaxed);
    e.other.store(other, std::memory_order_relaxed);
    e.kind.store(kind, std::memory_order_release);
}
inline void NoteClearPendingLate(u64 key, u64 job, u64 higher) noexcept {
    if (!on.load(std::memory_order_relaxed)) return;
    Add(ClearPendingLate);
    late_keys[late_keys_n.fetch_add(1, std::memory_order_relaxed) % late_keys.size()].store(
        key, std::memory_order_relaxed);
    NoteLateEvent(1, key, job, higher);
}
/// Where a clear-pending is taken (`taken`: it was set): counted if its key was decided late.
inline void ClearPendingTaken(u64 key, u64 job, bool taken) noexcept {
    if (!taken || !on.load(std::memory_order_relaxed) || late_keys_n.load(std::memory_order_relaxed) == 0) return;
    for (const auto& k : late_keys) {
        if (k.load(std::memory_order_relaxed) == key) {
            Add(PassOnLate);
            NoteLateEvent(2, key, job, 0);
            return;
        }
    }
}
/// The sequencer, as it replays a list.
inline void NoteList(u32 owner, u32 how, u32 tags, u64 first, u64 last, u64 key) noexcept {
    if (!on.load(std::memory_order_relaxed)) return;
    Submit& s = current;
    if (first != 0) {
        s.job_lo = s.job_lo == 0 ? first : std::min(s.job_lo, first);
        s.job_hi = std::max(s.job_hi, last);
    }
    s.owners |= 1u << std::min<u32>(owner, 31);
    if (s.notes < s.list.size()) {
        s.list[s.notes] = {first, last, key, owner << 24 | (tags & 0xffff) << 8 | (how & 0xff)};
    }
    ++s.notes;
}

/// At each queue submit, before it is made: the summary of what it carries.
inline void Seal(u64 tick, u64 gpu_done, u32 level, bool split) noexcept {
    if (!on.load(std::memory_order_relaxed)) return;
    Submit& s = current;
    for (u32 i = 0; i < CountN; ++i) s.n[i] = pending[i].exchange(0, std::memory_order_relaxed);
    s.tick = tick;
    s.gpu_done = gpu_done;
    s.level = level;
    s.split = split ? 1 : 0;
    const u64 at = sealed.load(std::memory_order_relaxed);
    // free18: against the last submit with jobs (a no-job submit seals level 0).
    s.switched = level != 0 && last_level != 0 && level != last_level ? 1 : 0;
    if (level != 0) last_level = level;
    s.compiled_from = at > 0 ? ring[(at - 1) % Ring].compiled_to : 0;
    s.compiled_to = compiled_n.load(std::memory_order_acquire);
    s.serial = at + 1;
    ring[at % Ring] = s;
    sealed.store(at + 1, std::memory_order_release);
    current = {};
}

// FEAT-SGT-079 (free35, SHADGT_STALL_BOOK=1, opt-in, off by default): for a stall (the watchdog's 10 s with the device
// alive), each kept submit's semaphore waits and signals, read against the semaphores' values when the watchdog gives
// up (StallDump), and the last draws and dispatches replayed into the oldest unfinished ones (the command records of
// free25, kept with the submit they were replayed into, with no checkpoint asked of the driver). Off: nothing more
// than before (the command records' one relaxed load).
inline bool StallBookRequested() {
    static const bool requested = [] {
        const char* env = std::getenv("SHADGT_STALL_BOOK");
        return env && (env[0] == '1' || env[0] == '2');
    }();
    return requested;
}
/// FEAT-SGT-079 (free38): SHADGT_STALL_BOOK=1 is the full book (the command records too: a note per command at record and
/// one more ring call at replay, which slows the recorders and changes their arrival order). =2 is the light book: only
/// each submit's waits and signals (noted by the sequencer at the submit), printed against the values at give-up;
/// nothing per command on either side.
inline bool StallBookFull() {
    static const bool full = [] {
        const char* env = std::getenv("SHADGT_STALL_BOOK");
        return env && env[0] == '1';
    }();
    return full;
}
/// Names for the semaphores the stall book prints (the work timeline, the feed, the arena).
inline std::array<std::atomic<u64>, 8> sem_handles{};
inline std::array<std::atomic<const char*>, 8> sem_names{};
inline void NameSemaphore(u64 handle, const char* name) noexcept {
    if (!StallBookRequested() || handle == 0) return;
    for (u32 i = 0; i < sem_handles.size(); ++i) {
        u64 free = 0;
        if (sem_handles[i].load(std::memory_order_acquire) == handle) return;
        if (sem_handles[i].compare_exchange_strong(free, handle, std::memory_order_acq_rel)) {
            sem_names[i].store(name, std::memory_order_release);
            return;
        }
    }
}
inline const char* SemaphoreName(u64 handle) noexcept {
    for (u32 i = 0; i < sem_handles.size(); ++i) {
        if (sem_handles[i].load(std::memory_order_acquire) == handle) {
            const char* name = sem_names[i].load(std::memory_order_acquire);
            return name ? name : "named";
        }
    }
    return "unnamed";
}
/// The sequencer, before Seal: the submit's waits and signals.
inline void NoteSemaphores(u32 waits, const u64* wait_sem, const u64* wait_val, u32 signals, const u64* signal_sem,
                           const u64* signal_val) noexcept {
    Submit& s = current;
    s.waits = std::min<u32>(waits, 4), s.signals = std::min<u32>(signals, 4);
    for (u32 i = 0; i < s.waits; ++i) s.wait_sem[i] = wait_sem[i], s.wait_val[i] = wait_val[i];
    for (u32 i = 0; i < s.signals; ++i) s.signal_sem[i] = signal_sem[i], s.signal_val[i] = signal_val[i];
}

// Checkpoints (SHADGT_LOST_CHECKPOINTS=1).
inline std::atomic<bool> checkpoints{false};
/// FEAT-SGT-079 (free35): the command records are kept (checkpoints, or the stall book).
inline std::atomic<bool> records{false};
inline constexpr u64 MarkerSlots = 4096;
struct Marker {
    std::atomic<u64> id{0}, first{0}, last{0}, info{0};
};
inline std::array<Marker, MarkerSlots> markers{};
inline std::atomic<u64> marker_next{0};
inline bool CheckpointsRequested() {
    static const bool requested = [] {
        const char* env = std::getenv("SHADGT_LOST_CHECKPOINTS");
        return env && env[0] == '1';
    }();
    return requested;
}
/// The sequencer: before (end = false) and after (end = true) a list it replays.
inline void Checkpoint(vk::CommandBuffer cmd, u32 owner, u64 first, u64 last, bool end) noexcept {
    if (!checkpoints.load(std::memory_order_relaxed)) return;
    const auto set = VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdSetCheckpointNV;
    if (!set) return;
    const u64 id = marker_next.fetch_add(1, std::memory_order_relaxed) + 1;
    Marker& m = markers[id % MarkerSlots];
    m.first.store(first, std::memory_order_relaxed);
    m.last.store(last, std::memory_order_relaxed);
    m.info.store(u64(owner) << 1 | (end ? 1 : 0) | (sealed.load(std::memory_order_relaxed) + 1) << 8,
                 std::memory_order_relaxed);
    m.id.store(id, std::memory_order_release);
    // An opaque number; the driver never reads through it.
    set(static_cast<VkCommandBuffer>(cmd), reinterpret_cast<const void*>(uintptr_t(id)));
}

// FEAT-SGT-079 (free25, SHADGT_LOST_CHECKPOINTS=1): a checkpoint before each draw, dispatch, copy, clear,
// fill, barrier and pass begin/end recorded through CmdBuf, inside the lists too, each with a small record
// made at record (the command's arguments, the recorder and job, the draw's pipeline and binds) and given its
// number where it is replayed, so the numbers follow the GPU's order within a list. Nothing when off: one
// relaxed load per command. Commands recorded outside CmdBuf (the RHI lists' write-back and fill passes)
// have none.
enum CmdKind : u32 {
    CkDraw, CkDrawIndexed, CkDrawIndirect, CkDrawIndexedIndirect, CkDrawIndirectCount, CkDrawIndexedIndirectCount,
    CkDispatch, CkDispatchIndirect, CkCopyBuffer, CkCopyBufferToImage, CkCopyImageToBuffer, CkCopyImage, CkResolve,
    CkBlit, CkClearColor, CkClearDepth, CkFill, CkUpdate, CkBarrier, CkPassBegin, CkPassEnd, CkQueryCopy, CkKinds,
};
inline constexpr const char* kCmdKind[CkKinds] = {
    "draw (vertices, instances, first vertex, first instance)",
    "draw indexed (indices, instances, first index, vertex offset, first instance)",
    "draw indirect (buffer, offset, draws, stride)",
    "draw indexed indirect (buffer, offset, draws, stride)",
    "draw indirect count (buffer, offset, count buffer, count offset, max draws, stride)",
    "draw indexed indirect count (buffer, offset, count buffer, count offset, max draws, stride)",
    "dispatch (x, y, z)",
    "dispatch indirect (buffer, offset)",
    "copy buffer (source, destination, regions, first region's source offset, destination offset, size)",
    "copy buffer to image (source, image, regions, first region's buffer offset)",
    "copy image to buffer (image, destination, regions, first region's buffer offset)",
    "copy image (source, destination, regions)",
    "resolve image (source, destination, regions)",
    "blit image (source, destination)",
    "clear colour image (image, ranges)",
    "clear depth/stencil image (image, ranges)",
    "fill buffer (destination, offset, size, data)",
    "update buffer (destination, offset, size)",
    "barrier (memory, buffer, image barriers, first two images)",
    "pass begin (colour attachments, first colour view, depth view, width, height)",
    "pass end",
    "copy query results (pool, first, count, destination, offset)",
};
/// FEAT-SGT-079 (free25c): a buffer-to-image copy's regions (the first and the last), at record.
struct CopyRegions {
    u32 count = 0, first_mip = 0, first_layer = 0, first_layers = 0, last_mip = 0, last_layers = 0;
    u32 first_w = 0, first_h = 0, first_d = 0, last_w = 0, last_h = 0, last_d = 0;
    u64 last_offset = 0;
};
/// FEAT-SGT-079 (free25c): what the caller knows of a buffer-to-image copy (the sequencer's S7 tickets).
struct CopyNote {
    u32 from = 0; ///< 0 not known (a recorder's upload), 1 an S7 ticket at its taker's point, 2 at a later user's
    u32 img_w = 0, img_h = 0, img_d = 0, img_mips = 0, img_layers = 0, img_format = 0;
    u32 given_up = 0; ///< the image's entry gave it up before the settle (held by the ticket)
    u32 untiled = 0;  ///< the source is the untile scratch the snapshot was untiled into
    u64 made_job = 0, src_size = 0, ticket_job = 0, ticket_gen = 0;
    CopyRegions regions{};
};
struct CmdNote {
    u32 kind = 0, owner = 0;
    u32 where = 0; ///< 0 the session's list, 1 an upload buffer, 2 a recorder's list (slot), 3 direct
    /// Since the thread's last draw or dispatch: null storage descriptors in its descriptor writes (the handle check,
    /// at record, kept sets too) and null storage bindings the shader writes (NoteNullStorage).
    u32 null_storage = 0, null_written = 0;
    u32 index_type = 0, vertex_count = 0;
    u64 job = 0;
    std::array<u64, 6> a{};
    u64 pipe = 0, stage0 = 0, stage1 = 0; ///< a draw's or dispatch's pipeline key hash and programs (VS or CS, FS)
    u64 index_buffer = 0, index_offset = 0, index_guest = 0, index_bytes = 0;
    std::array<u64, 2> vertex_buffer{}, vertex_offset{};
    CopyNote copy{}; ///< free25c: a buffer-to-image copy's
};
struct CmdSlot {
    std::atomic<u64> id{0};
    CmdNote note{};
    u64 serial = 0; ///< FEAT-SGT-079 (free25d): its record's number (a pass begin's attachments are found by it)
    u64 list_first = 0, list_last = 0;
    u32 list_owner = 0; ///< the owner + 1 (0: no list the sequencer picked; zero, so the slots take no file space)
    u64 submit = 0; ///< FEAT-SGT-079 (free35): the lost book's number of the submit it was replayed into
};
inline constexpr u64 CmdSlots = 16384;
inline std::array<CmdSlot, CmdSlots> cmd_slots{};
/// The recording thread's: the last binds and pipeline noted, carried into its next draw's record.
inline thread_local CmdNote t_cmd{};
/// free25c: the caller's facts for its next buffer-to-image copy, and that copy's regions.
inline thread_local CopyNote t_copy_from{};
inline thread_local CopyRegions t_regions{};
/// The sequencer's: the list it is replaying (owner ~0: none picked).
inline thread_local u32 t_list_owner = ~0u;
inline thread_local u64 t_list_first = 0, t_list_last = 0;
/// The renderer's: the job and recorder of the calling thread.
inline std::atomic<u64 (*)()> job_of{nullptr};
inline std::atomic<u32 (*)()> owner_of{nullptr};
inline bool CommandsOn() noexcept {
    return records.load(std::memory_order_relaxed); // FEAT-SGT-079 (free35): checkpoints or the stall book
}
/// At a draw or dispatch, before it is recorded: its pipeline, programs and guest indices.
inline void NotePipe(u64 pipe, u64 stage0, u64 stage1, u64 index_guest = 0, u64 index_bytes = 0) noexcept {
    if (!CommandsOn()) return;
    t_cmd.pipe = pipe, t_cmd.stage0 = stage0, t_cmd.stage1 = stage1;
    t_cmd.index_guest = index_guest, t_cmd.index_bytes = index_bytes;
}
inline void NoteNullDescriptor() noexcept {
    if (CommandsOn()) ++t_cmd.null_storage;
}
inline void NoteNullWritten() noexcept {
    if (CommandsOn()) ++t_cmd.null_written;
}
inline void NoteIndexBind(u64 buffer, u64 offset, u32 type) noexcept {
    if (!CommandsOn()) return;
    t_cmd.index_buffer = buffer, t_cmd.index_offset = offset, t_cmd.index_type = type;
}
inline void NoteVertexBind(u32 first, u32 count, const u64* buffers, const u64* offsets) noexcept {
    if (!CommandsOn()) return;
    if (first == 0) t_cmd.vertex_count = count;
    for (u32 i = 0; i < count && first + i < 2; ++i) {
        t_cmd.vertex_buffer[first + i] = buffers[i], t_cmd.vertex_offset[first + i] = offsets[i];
    }
}
/// The record of a command, at record.
inline CmdNote NoteNow(u32 kind, u32 where, const std::array<u64, 6>& a) noexcept {
    CmdNote n = t_cmd;
    n.kind = kind, n.where = where, n.a = a;
    if (kind == CkCopyBufferToImage) { // free25c
        n.copy = t_copy_from;
        n.copy.regions = t_regions;
    }
    t_regions = {};
    const auto job = job_of.load(std::memory_order_relaxed);
    const auto owner = owner_of.load(std::memory_order_relaxed);
    n.job = job ? job() : 0;
    n.owner = owner ? owner() : ~0u;
    const bool work = kind <= CkDispatchIndirect;
    if (work) t_cmd.null_storage = t_cmd.null_written = 0; // the next draw's own
    if (!work) n.pipe = n.stage0 = n.stage1 = n.index_guest = n.index_bytes = 0, n.null_storage = n.null_written = 0;
    return n;
}
/// FEAT-SGT-079 (free25b): the records wait for their replay here, not in the command ring: the ring
/// carries only the record's number (free25 put the ~200-byte record in the ring beside every command,
/// which filled a recorder's ring while it held `mutex`: a lock-up). Made when the checkpoints are turned on.
struct NoteSlot {
    std::atomic<u64> serial{0};
    CmdNote note{};
};
inline constexpr u64 NoteSlots = u64{1} << 17;
inline std::unique_ptr<NoteSlot[]> notes;
inline std::atomic<u64> note_next{0};
inline std::atomic<u64> notes_overwritten{0};
inline u64 StoreNote(const CmdNote& note) noexcept {
    const u64 serial = note_next.fetch_add(1, std::memory_order_relaxed) + 1;
    NoteSlot& s = notes[serial % NoteSlots];
    s.serial.store(0, std::memory_order_relaxed);
    s.note = note;
    s.serial.store(serial, std::memory_order_release);
    return serial;
}
/// FEAT-SGT-079 (free25d): a pass begin's attachments, beside its record (found by the record's number): the
/// views, their layouts, and which load ops clear, as recorded and (the sequencer-decided ones) as replayed.
struct PassNote {
    std::atomic<u64> serial{0};
    u32 colors = 0, width = 0, height = 0, decided_later = 0;
    std::array<u64, 3> views{}; ///< colour 0, colour 1, depth (or stencil)
    std::array<u32, 3> layouts{};
    u32 ops_record = 0; ///< a clearing load op: bits 0-7 colours, 8 depth, 9 stencil
    u32 ops_replay = 0; ///< the same as decided where it was replayed, bit 31 set once it was
};
inline constexpr u64 PassSlots = 4096;
inline std::unique_ptr<PassNote[]> passes; ///< made with `notes`
inline u32 PassOps(const vk::RenderingInfo& info) noexcept {
    u32 ops = 0;
    for (u32 i = 0; i < info.colorAttachmentCount && i < 8; ++i) {
        ops |= u32(info.pColorAttachments[i].loadOp == vk::AttachmentLoadOp::eClear) << i;
    }
    if (info.pDepthAttachment) ops |= u32(info.pDepthAttachment->loadOp == vk::AttachmentLoadOp::eClear) << 8;
    if (info.pStencilAttachment) ops |= u32(info.pStencilAttachment->loadOp == vk::AttachmentLoadOp::eClear) << 9;
    return ops;
}
inline void NotePass(u64 serial, const vk::RenderingInfo& info, bool decided_later) noexcept {
    if (serial == 0 || !passes) return;
    PassNote& p = passes[serial % PassSlots];
    p.serial.store(0, std::memory_order_relaxed);
    p.colors = info.colorAttachmentCount, p.width = info.renderArea.extent.width;
    p.height = info.renderArea.extent.height, p.decided_later = decided_later ? 1u : 0u;
    p.views = {}, p.layouts = {};
    for (u32 i = 0; i < info.colorAttachmentCount && i < 2; ++i) {
        p.views[i] = reinterpret_cast<u64>(static_cast<VkImageView>(info.pColorAttachments[i].imageView));
        p.layouts[i] = u32(info.pColorAttachments[i].imageLayout);
    }
    const vk::RenderingAttachmentInfo* ds = info.pDepthAttachment ? info.pDepthAttachment : info.pStencilAttachment;
    if (ds) p.views[2] = reinterpret_cast<u64>(static_cast<VkImageView>(ds->imageView)), p.layouts[2] = u32(ds->imageLayout);
    p.ops_record = PassOps(info), p.ops_replay = 0;
    p.serial.store(serial, std::memory_order_release);
}
/// The sequencer, at a sequencer-decided begin, before it is recorded: the load ops it decided.
inline void NotePassReplay(u64 serial, const vk::RenderingInfo& info) noexcept {
    if (serial == 0 || !passes) return;
    PassNote& p = passes[serial % PassSlots];
    if (p.serial.load(std::memory_order_acquire) == serial) p.ops_replay = PassOps(info) | 1u << 31;
}
/// free25d: a handle's state now in the handle check's sets (kind: DeadHandles::DeadKind).
inline std::string HandleState(u64 value, int kind) {
    if (value == 0) return "null";
    Native::DeadHandles::DeadInfo info{};
    const int state = Native::DeadHandles::StateOf(value, kind, info);
    if (!Native::DeadHandles::track.load(std::memory_order_relaxed)) return "not tracked (handle check off)";
    if (state == 0) return "live as far as the check knows";
    const std::string unlink = info.rule ? fmt::format("given up by {} (guest {:#x}..{:#x}) on job {}, jobs taken {}",
                                                       info.rule, info.begin, info.end, info.rule_job, info.rule_taken)
                                         : std::string{"given up where no rule is noted"};
    if (state == 1) return fmt::format("GIVEN UP, not destroyed yet: {}", unlink);
    return fmt::format("DESTROYED (#{} at {} on thread {}, job {}, jobs taken {}): {}", info.serial,
                       info.site ? info.site : "a site with no label", info.thread, info.job, info.taken, unlink);
}

/// Where the command is replayed, before it: its number, its record kept, the checkpoint set.
inline void SetCommandCheckpoint(vk::CommandBuffer cmd, u64 serial) noexcept {
    const auto set = VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdSetCheckpointNV;
    const bool marks = set && checkpoints.load(std::memory_order_relaxed); // free35: the stall book keeps records only
    if (!cmd || !notes) return;
    const u64 id = marker_next.fetch_add(1, std::memory_order_relaxed) + 1;
    CmdSlot& s = cmd_slots[id % CmdSlots];
    s.id.store(0, std::memory_order_relaxed);
    const NoteSlot& n = notes[serial % NoteSlots];
    if (n.serial.load(std::memory_order_acquire) == serial) {
        s.note = n.note;
    } else {
        s.note = {};
        s.note.where = 4; // its record was overwritten before its replay
        notes_overwritten.fetch_add(1, std::memory_order_relaxed);
    }
    s.list_owner = t_list_owner == ~0u ? 0 : t_list_owner + 1, s.list_first = t_list_first, s.list_last = t_list_last;
    s.serial = serial;
    s.submit = sealed.load(std::memory_order_relaxed) + 1; // FEAT-SGT-079 (free35): the sequencer's next seal
    s.id.store(id, std::memory_order_release);
    if (marks) set(static_cast<VkCommandBuffer>(cmd), reinterpret_cast<const void*>(uintptr_t(id)));
}
inline std::string CommandText(u64 id, const CmdSlot& s) {
    const CmdNote& n = s.note;
    static constexpr const char* kWhere[5] = {"the session's list", "an upload buffer", "a recorder's list", "direct",
                                              "(record overwritten before its replay)"};
    std::string args;
    for (u32 i = 0; i < n.a.size(); ++i) args += fmt::format("{}{:#x}", i ? ", " : "", n.a[i]);
    std::string text = fmt::format("#{} {} = {}; recorded by owner {} job {} into {}; replayed in {}", id,
                                   kCmdKind[std::min<u32>(n.kind, CkKinds - 1)], args, n.owner == ~0u ? -1 : int(n.owner),
                                   n.job, kWhere[std::min<u32>(n.where, 4)],
                                   s.list_owner == 0 ? std::string{"no list the sequencer picked"}
                                                     : fmt::format("owner {}'s list jobs {}-{}", s.list_owner - 1,
                                                                     s.list_first, s.list_last));
    if (n.kind <= CkDispatchIndirect) {
        text += fmt::format(" | pipeline {:#x} programs {:#x} / {:#x} | null storage descriptors written for it {}, "
                            "null storage bindings the shader writes {}",
                            n.pipe, n.stage0, n.stage1, n.null_storage, n.null_written);
    }
    if (n.kind == CkCopyBufferToImage) { // free25c
        const CopyNote& c = n.copy;
        const CopyRegions& r = c.regions;
        text += fmt::format(" | regions {}: first mip {} layers {}+{} extent {}x{}x{}, last mip {} layers {} extent "
                            "{}x{}x{} buffer offset {:#x}",
                            r.count, r.first_mip, r.first_layer, r.first_layers, r.first_w, r.first_h, r.first_d,
                            r.last_mip, r.last_layers, r.last_w, r.last_h, r.last_d, r.last_offset);
        static constexpr const char* kFrom[3] = {"not known (a recorder's upload)", "an S7 ticket at its taker's point",
                                                 "an S7 ticket at a later user's point"};
        text += fmt::format(" | from {}", kFrom[std::min<u32>(c.from, 2)]);
        if (c.from != 0) {
            text += fmt::format(" (ticket job {} upload {}): image {}x{}x{} mips {} layers {} format {} made by job {}, "
                                "given up by its entry before the settle {}; source {} bytes{}",
                                c.ticket_job, c.ticket_gen, c.img_w, c.img_h, c.img_d, c.img_mips, c.img_layers,
                                c.img_format, c.made_job, c.given_up ? "yes (held by the ticket)" : "no", c.src_size,
                                c.untiled ? " (snapshot; the copy reads the untile scratch)" : "");
        }
    }
    if (n.kind <= CkDrawIndexedIndirectCount) {
        text += fmt::format(" | index buffer {:#x} + {:#x} ({}), guest indices at {:#x} {:#x} bytes | vertex binds {}: "
                            "{:#x} + {:#x}, {:#x} + {:#x}",
                            n.index_buffer, n.index_offset, n.index_type == 0 ? "16-bit" : "32-bit", n.index_guest,
                            n.index_bytes, n.vertex_count, n.vertex_buffer[0], n.vertex_offset[0], n.vertex_buffer[1],
                            n.vertex_offset[1]);
    }
    // FEAT-SGT-079 (free25d): a pass begin's attachments, and an image a command writes, as the handle check
    // knows them now (read at the dump: given up or destroyed since its replay shows here).
    if (n.kind == CkPassBegin) {
        const PassNote* p = passes ? &passes[s.serial % PassSlots] : nullptr;
        if (p && s.serial != 0 && p->serial.load(std::memory_order_acquire) == s.serial) {
            text += fmt::format(" | {}x{}, {} colour, loads that clear as recorded {:#x}, as replayed {}{}", p->width,
                                p->height, p->colors, p->ops_record,
                                (p->ops_replay >> 31) ? fmt::format("{:#x}", p->ops_replay & 0x3ff) : std::string{"-"},
                                p->decided_later ? " (clears the sequencer decides)" : "");
            static constexpr const char* kSlot[3] = {"colour 0", "colour 1", "depth/stencil"};
            for (u32 i = 0; i < 3; ++i) {
                if (p->views[i] == 0) continue;
                text += fmt::format(" | {} view {:#x} layout {}: {}", kSlot[i], p->views[i], p->layouts[i],
                                    HandleState(p->views[i], Native::DeadHandles::DeadView));
            }
        } else {
            text += " | attachments' record overwritten or not kept";
        }
    }
    if (n.kind == CkBarrier) { // a layout change (an S6 init among them) writes the image
        for (u32 i = 3; i < 5; ++i) {
            if (n.a[i] != 0) {
                text += fmt::format(" | barrier image {:#x}: {}", n.a[i], HandleState(n.a[i], Native::DeadHandles::DeadImage));
            }
        }
    }
    const u64 written_image = n.kind == CkClearColor || n.kind == CkClearDepth ? n.a[0]
                              : n.kind == CkCopyBufferToImage || n.kind == CkCopyImage || n.kind == CkResolve ||
                                        n.kind == CkBlit
                                  ? n.a[1]
                                  : 0;
    if (written_image != 0) {
        text += fmt::format(" | image written {:#x}: {}", written_image,
                            HandleState(written_image, Native::DeadHandles::DeadImage));
    }
    return text;
}

inline std::string Tags(u32 tags) {
    std::string t;
    static constexpr const char* kTag[6] = {"WHOLLY BEFORE", "holding the last job", "raised", "HUD",
                                            "closed run", "mark short"};
    for (u32 i = 0; i < 6; ++i) {
        if (tags & (1u << i)) t += fmt::format("{}{}", t.empty() ? "" : "+", kTag[i]);
    }
    return t.empty() ? std::string{"in order"} : t;
}

/// Once, after the device was lost (Instance::LogDeviceFault).
inline void Dump(VkQueue queue) {
    if (on.load(std::memory_order_relaxed)) {
        static constexpr const char* kHow[5] = {"by key", "by mark", "closed run", "after 50 ms", "publish order"};
        const u64 n = sealed.load(std::memory_order_acquire);
        LOG_CRITICAL(Render_Vulkan,
                     "FEAT-SGT-079 free15 lost book: the last {} submits, newest first (the one that reported "
                     "the loss is not necessarily the one that faulted: each still in flight is a candidate; "
                     "'GPU done' is the tick known done when it was sealed). Read while the sequencer may still "
                     "run: a racing entry may be torn.",
                     std::min<u64>(n, DumpShown));
        for (u64 back = 0; back < DumpShown && back < n; ++back) {
            const Submit& s = ring[(n - 1 - back) % Ring];
            std::string counts;
            for (u32 i = 0; i < CountN; ++i) {
                if (s.n[i] != 0) counts += fmt::format("{}{} {}", counts.empty() ? "" : ", ", kCount[i], s.n[i]);
            }
            std::string lists;
            for (u32 i = 0; i < std::min<u32>(s.notes, u32(s.list.size())); ++i) {
                const ListNote& l = s.list[i];
                lists += fmt::format("{}[owner {} jobs {}-{} key {} {} {}]", lists.empty() ? "" : " ", l.info >> 24,
                                     l.first, l.last, l.key, kHow[std::min<u32>(l.info & 0xff, 4)],
                                     Tags((l.info >> 8) & 0xffff));
            }
            // Whether its jobs hold one that took (or set late) a clear-pending decided out of order.
            std::string late_here;
            for (const auto& e : late) {
                const u32 kind = e.kind.load(std::memory_order_acquire);
                const u64 job = e.job.load(std::memory_order_relaxed);
                if (kind == 0 || job == 0 || s.job_lo == 0 || job < s.job_lo || job > s.job_hi) continue;
                late_here += fmt::format("{}{} key {:#x} at job {}", late_here.empty() ? "" : ", ",
                                         kind == 2 ? "TOOK an out-of-order clear-pending" : "set one late",
                                         e.key.load(std::memory_order_relaxed), job);
            }
            // FEAT-SGT-079 (free18): the pipelines compiled since the submit before (the last 8 of them).
            std::string made;
            const u64 cn = compiled_n.load(std::memory_order_acquire);
            for (u64 i = std::max(s.compiled_from, s.compiled_to >= 8 ? s.compiled_to - 8 : 0); i < s.compiled_to; ++i) {
                if (cn > i + compiled.size()) continue; // overwritten since
                made += fmt::format("{}{} {:#x}", made.empty() ? "" : ", ",
                                    compiled_compute[i % compiled.size()].load(std::memory_order_relaxed) ? "compute" : "graphics",
                                    compiled[i % compiled.size()].load(std::memory_order_relaxed));
            }
            LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free18 lost book: submit -{} (#{}): level switch in it {}; "
                                        "pipelines compiled since the submit before {}: {}",
                         back, s.serial, s.switched ? "YES" : "no", s.compiled_to - s.compiled_from,
                         made.empty() ? "none" : made);
            LOG_CRITICAL(Render_Vulkan,
                         "FEAT-SGT-079 free15 lost book: submit -{} (#{}) {} tick {} (GPU done {}): jobs {}-{}, owners "
                         "{:#x}, level {}; out-of-order clear-pending in its job range: {}; {} lists ({} shown: {}); {}",
                         back, s.serial, s.split ? "split" : "real", s.tick, s.gpu_done, s.job_lo, s.job_hi, s.owners,
                         s.level, late_here.empty() ? "none" : late_here, s.notes,
                         std::min<u32>(s.notes, u32(s.list.size())), lists.empty() ? "none" : lists,
                         counts.empty() ? "no counts" : counts);
        }
        for (u64 i = 0; i < late.size() && i < late_n.load(std::memory_order_relaxed); ++i) {
            const LateEvent& e = late[i];
            LOG_CRITICAL(Render_Vulkan,
                         "FEAT-SGT-079 free15 lost book: clear-pending event {}: key {:#x} job {}{}",
                         e.kind.load(std::memory_order_acquire) == 2 ? "taken" : "decided late",
                         e.key.load(std::memory_order_relaxed), e.job.load(std::memory_order_relaxed),
                         e.kind.load(std::memory_order_relaxed) == 1
                             ? fmt::format(" (a higher job {} decided it first)", e.other.load(std::memory_order_relaxed))
                             : std::string{});
        }
        // What is open now (not sealed: the next submit's).
        LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free15 lost book: open since the last seal: {} lists, jobs {}-{}",
                     current.notes, current.job_lo, current.job_hi);
    }
    if (!checkpoints.load(std::memory_order_relaxed)) return;
    const auto get = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetQueueCheckpointDataNV;
    if (!get || !queue) {
        LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free15 checkpoints: vkGetQueueCheckpointDataNV unavailable");
        return;
    }
    u32 count = 0;
    get(queue, &count, nullptr);
    if (count == 0 || count > 256) {
        LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free15 checkpoints: the driver gave {} (recorded {})", count,
                     marker_next.load(std::memory_order_relaxed));
        return;
    }
    std::vector<VkCheckpointDataNV> data(count);
    for (auto& d : data) d.sType = VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV;
    get(queue, &count, data.data());
    for (u32 i = 0; i < count && i < data.size(); ++i) {
        const u64 id = u64(uintptr_t(data[i].pCheckpointMarker));
        const Marker& m = markers[id % MarkerSlots];
        if (id != 0 && m.id.load(std::memory_order_acquire) == id) {
            const u64 info = m.info.load(std::memory_order_relaxed);
            LOG_CRITICAL(Render_Vulkan,
                         "FEAT-SGT-079 free15 checkpoint: stage {:#x} reached #{}: {} owner {}'s list jobs {}-{} "
                         "(lost book submit #{}); latest recorded #{}",
                         u32(data[i].stage), id, (info & 1) ? "after" : "before", (info >> 1) & 0x7f,
                         m.first.load(std::memory_order_relaxed), m.last.load(std::memory_order_relaxed), info >> 8,
                         marker_next.load(std::memory_order_relaxed));
            // FEAT-SGT-079 (free25): the list's commands with a checkpoint (numbered before its "before"
            // marker: they are given theirs where the list is replayed, which is before it is run).
            if ((info & 1) == 0) {
                const u32 owner = u32((info >> 1) & 0x7f);
                const u64 first = m.first.load(std::memory_order_relaxed), last = m.last.load(std::memory_order_relaxed);
                std::vector<u64> ids;
                for (const CmdSlot& s : cmd_slots) {
                    const u64 at = s.id.load(std::memory_order_acquire);
                    if (at != 0 && s.list_owner == owner + 1 && s.list_first == first && s.list_last == last) ids.push_back(at);
                }
                std::ranges::sort(ids);
                // Its own commands (a recorder's list) and (free25d) what the sequencer recorded into it as it replayed
                // it ("direct": its init and settle points, which run after the marker too); the session's and
                // uploads ran before the marker.
                std::erase_if(ids, [](u64 at) {
                    const u32 where = cmd_slots[at % CmdSlots].note.where;
                    return where != 2 && where != 3;
                });
                std::array<u32, CkKinds> by_kind{};
                for (const u64 at : ids) ++by_kind[std::min<u32>(cmd_slots[at % CmdSlots].note.kind, CkKinds - 1)];
                std::string kinds;
                for (u32 k = 0; k < CkKinds; ++k) {
                    if (by_kind[k] != 0) kinds += fmt::format("{}{} {}", kinds.empty() ? "" : ", ", by_kind[k], kCmdKind[k]);
                }
                LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free25 checkpoint: that list holds {} commands with a "
                                            "checkpoint (kept), none reached at this stage: {}",
                             ids.size(), kinds.empty() ? "none kept" : kinds);
                // The first 12, then every command that writes memory other than through a pass (dispatches,
                // copies, fills, updates, clears, resolves, blits, query copies) and every draw with a null
                // storage binding its shader writes (128 at most).
                u32 shown = 0;
                for (u64 k = 0; k < ids.size() && shown < 140; ++k) {
                    const CmdSlot& s = cmd_slots[ids[k] % CmdSlots];
                    const u32 kind = s.note.kind;
                    const bool writes = (kind >= CkDispatch && kind <= CkUpdate) || kind == CkQueryCopy;
                    // free25d: and every pass begin (its attachments) and what the sequencer recorded into the list
                    if (k < 12 || writes || kind == CkPassBegin || s.note.where == 3 ||
                        (kind <= CkDrawIndexedIndirectCount && s.note.null_written != 0)) {
                        LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free25   {}", CommandText(ids[k], s));
                        ++shown;
                    }
                }
            }
        } else if (id != 0 && cmd_slots[id % CmdSlots].id.load(std::memory_order_acquire) == id) {
            // FEAT-SGT-079 (free25): a command's checkpoint: the GPU reached the point before it at this stage.
            // The fault is in it or in a later one; between two checkpoints run commands with none (binds,
            // push constants, descriptor writes, dynamic state).
            const CmdSlot& s = cmd_slots[id % CmdSlots];
            LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free25 checkpoint: stage {:#x} reached command {}; latest recorded #{} "
                         "(free25b: records overwritten before their replay {})",
                         u32(data[i].stage), CommandText(id, s), marker_next.load(std::memory_order_relaxed),
                         notes_overwritten.load(std::memory_order_relaxed));
            u32 shown = 0;
            for (u64 next = id + 1; next < id + CmdSlots && next <= marker_next.load(std::memory_order_relaxed) && shown < 16;
                 ++next) {
                const CmdSlot& t = cmd_slots[next % CmdSlots];
                if (t.id.load(std::memory_order_acquire) != next || t.list_owner != s.list_owner ||
                    t.list_first != s.list_first || t.list_last != s.list_last || t.note.where != s.note.where) {
                    continue;
                }
                LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free25   then {}", CommandText(next, t));
                ++shown;
            }
        } else {
            LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free15 checkpoint: stage {:#x} reached #{} (slot reused)",
                         u32(data[i].stage), id);
        }
    }
}

/// FEAT-SGT-079 (free35, SHADGT_STALL_BOOK=1): once, when the present watchdog gives up on a GPU wait. Each kept
/// submit's waits and signals against the semaphores' values now (a wait not met holds its batch and every batch
/// after it in the queue), then the last draws and dispatches replayed into the two oldest unfinished submits (their
/// vertex, index and instance counts, and the indirect ones' buffers). Read while the sequencer may still run.
inline void StallDump(VkDevice device) {
    if (!StallBookRequested()) return;
    static std::atomic<bool> once{false};
    if (once.exchange(true)) return;
    const auto get = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetSemaphoreCounterValue
                         ? VULKAN_HPP_DEFAULT_DISPATCHER.vkGetSemaphoreCounterValue
                         : VULKAN_HPP_DEFAULT_DISPATCHER.vkGetSemaphoreCounterValueKHR;
    const auto now_of = [&](u64 sem, u64& value) {
        value = 0;
        if (!get || !device || sem == 0) return false;
        return get(device, reinterpret_cast<VkSemaphore>(uintptr_t(sem)), &value) == VK_SUCCESS;
    };
    const u64 n = sealed.load(std::memory_order_acquire);
    LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free35 stall book: the last {} submits, oldest first, their semaphores "
                                "against the values now (a wait NOT MET holds its batch and every later one)",
                 std::min<u64>(n, Ring));
    std::vector<u64> unfinished; // serials, oldest first
    for (u64 back = std::min<u64>(n, Ring); back-- > 0;) {
        const Submit& s = ring[(n - 1 - back) % Ring];
        std::string waits, signals;
        bool done = s.signals != 0;
        for (u32 i = 0; i < s.waits && i < 4; ++i) {
            u64 now = 0;
            const bool read = now_of(s.wait_sem[i], now);
            waits += fmt::format("{}{} {:#x} awaits {} now {} {}", waits.empty() ? "" : "; ", SemaphoreName(s.wait_sem[i]),
                                 s.wait_sem[i], s.wait_val[i], read ? fmt::format("{}", now) : std::string{"unread"},
                                 !read ? "" : now >= s.wait_val[i] ? "(met)" : "(NOT MET)");
        }
        for (u32 i = 0; i < s.signals && i < 4; ++i) {
            u64 now = 0;
            const bool read = now_of(s.signal_sem[i], now);
            done &= read && now >= s.signal_val[i];
            signals += fmt::format("{}{} {:#x} to {} now {} {}", signals.empty() ? "" : "; ",
                                   SemaphoreName(s.signal_sem[i]), s.signal_sem[i], s.signal_val[i],
                                   read ? fmt::format("{}", now) : std::string{"unread"},
                                   !read ? "" : now >= s.signal_val[i] ? "(signalled)" : "(NOT SIGNALLED)");
        }
        if (!done && s.signals != 0) unfinished.push_back(s.serial);
        if (!done && s.signals != 0 && back + 1 == std::min<u64>(n, Ring) && n > Ring) {
            LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free35 stall book: the oldest kept submit is unfinished: older ones "
                                        "are off the book (the blocking one may be among them)");
        }
        LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free35 stall book: submit #{} {} tick {} jobs {}-{} level {}, {}: waits [{}] "
                                    "signals [{}]",
                     s.serial, s.split ? "split" : "real", s.tick, s.job_lo, s.job_hi, s.level,
                     done ? "done" : s.signals == 0 ? "signals nothing (done unknown)" : "UNFINISHED",
                     waits.empty() ? "none" : waits, signals.empty() ? "none" : signals);
    }
    if (!records.load(std::memory_order_relaxed) || !notes) return;
    for (size_t k = 0; k < unfinished.size() && k < 2; ++k) {
        const u64 serial = unfinished[k];
        std::vector<u64> ids;
        for (const CmdSlot& slot : cmd_slots) {
            const u64 at = slot.id.load(std::memory_order_acquire);
            if (at != 0 && slot.submit == serial && slot.note.kind <= CkDispatchIndirect) ids.push_back(at);
        }
        std::ranges::sort(ids);
        LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free35 stall book: unfinished submit #{}: {} draws and dispatches kept, "
                                    "the last {}:",
                     serial, ids.size(), std::min<size_t>(ids.size(), 24));
        for (size_t i = ids.size() > 24 ? ids.size() - 24 : 0; i < ids.size(); ++i) {
            LOG_CRITICAL(Render_Vulkan, "FEAT-SGT-079 free35   {}", CommandText(ids[i], cmd_slots[ids[i] % CmdSlots]));
        }
    }
}

} // namespace Vulkan::LostBook
