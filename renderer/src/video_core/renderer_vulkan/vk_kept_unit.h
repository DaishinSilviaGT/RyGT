// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <vector>
#include "common/types.h"

namespace Vulkan {

/// FEAT-SGT-081 (SHADGT_KEPT_UNITS=1, with SHADGT_SEEN_SELECT=1): a run of plain draws that is
/// the same frame after frame is recorded once into a command list that is kept, and run again
/// in later frames instead of recording the run's draws.
///
/// The command processor cuts the draws into runs ("units"): a unit ends at any job that is not
/// a plain draw, at a length limit, and at the frame's end. Each draw has a word: everything its
/// recorded commands are made from (the registers, its stages' user data and flattened data,
/// its vertex V#s). When a unit closes, the command processor compares its words with the kept
/// copies the recorder published and leaves a verdict; the recorder reads it at the unit's
/// first draw. Without a verdict yet, the recorder records the draws as before and never waits.
struct KeptUnit {
    static constexpr u32 Copies = 4;
    /// The verdict of occurrence `occ`: occ << 8 | result (KeptResult or 1 + copy index).
    std::atomic<u64> verdict{};
    /// The word sequence the verdict is about, by occ & 3.
    std::array<std::atomic<u64>, 4> verdict_seq{};
    /// The kept copies' word sequences (0: none), written by the recorder.
    std::array<std::atomic<u64>, Copies> copy_seq{};
    /// The unit was long enough and steady enough last time: record its next occurrence into a
    /// list of its own, to be kept if its verdict says so.
    std::atomic<bool> keep_hint{};
    std::atomic<u32> length{}; ///< draws in its last occurrence
    /// FEAT-SGT-081 fed: set by the recorder when a buffer that could be read through the direct
    /// table was bound otherwise: from then on its address is compared, not fed.
    std::atomic<bool> exact{};
    /// What is fed to a kept copy of occurrence occ (by occ & 3), complete when its verdict is
    /// published: per draw, its stage count, then per stage: stage, flattened words count, the
    /// words, direct-eligible buffer count, then per buffer: slot, base low, base high, V# size low,
    /// V# size high.
    std::array<std::vector<u32>, 4> feed{};

    // Command processor only.
    u64 key = 0;
    u32 occ = 0;
    u32 unmatched_in_row = 0;
    std::array<u64, 4> last_seqs{}; ///< its words the last 4 times (a repeat of one is kept)
    std::array<u64, 4> last_parts{};
    std::vector<u32> probe_ud, probe_flat; ///< its first draw's user data / flattened last time
    bool repeated = false; ///< the last time repeated the time before
    u64 quiet_until = 0; ///< no keeping before this unit count

    // Recorder only: the kept copies (NativeRenderer::KeptCopy).
    std::array<void*, Copies> copies{};
    u32 next_victim = 0;
};

enum KeptResult : u8 {
    KeptNormal = 0,
    KeptKeep = 0x80,
};

/// Counters (SHADGT_SEEN_AB / SHADGT_SEEN_STATS lines): the recorder's, read by the command
/// processor's log line.
struct KeptRecorderStats {
    std::atomic<u64> reused_units{}, reused_draws{};
    std::atomic<u64> late{};      ///< a unit's first draw came before its verdict
    std::atomic<u64> stale{};     ///< the verdict's copy was replaced meanwhile
    std::atomic<u64> kept{}, kept_draws{};
    std::atomic<u64> tainted{};   ///< a candidate recorded something a kept list can't hold
    std::atomic<u64> discarded{}; ///< a clean candidate whose verdict did not keep it
    std::atomic<u64> released{};
    static constexpr u32 Stamps = 12;
    std::array<std::atomic<u64>, Stamps> stamp_failed{}; ///< by KeptStamp
    static constexpr u32 Taints = 16;
    std::array<std::atomic<u64>, Taints> taint{};         ///< by KeptTaint
};
inline KeptRecorderStats g_kept_stats;

enum KeptStamp : u32 {
    StampImages,    ///< pictures made or dropped, unmaps
    StampBuffers,   ///< buffer generation (mirrors, regions, dirty pages)
    StampViews,     ///< imported views
    StampSamplers,
    StampUploads,   ///< pictures waiting for an upload
    StampEntries,   ///< a picture of the unit has dirty sources, a rewrite or a twin
    StampRanges,    ///< a mirror or region it reads was written by the CPU (or is gone)
    StampOther,
    StampFeedBusy,  ///< every copy of these words still runs on the GPU
    StampFeedShape, ///< the feed does not match the copy's (flattened size, stages)
    StampFeedDirect,///< a fed buffer can't be read through the direct table at its new address
    StampFeedSize,  ///< ... or would be bound with another size there
};

enum KeptTaint : u32 {
    TaintSplice,     ///< the list was ended inside the unit
    TaintNotRing,    ///< not a deferred list
    TaintMirror,     ///< a mirror or region copy
    TaintUpload,     ///< picture uploads or rewrites
    TaintSources,    ///< part / whole copies
    TaintWriteback,
    TaintWrites,     ///< the draw writes guest memory or storage pictures
    TaintSnapshot,   ///< a snapshot copy of guest memory
    TaintQuery,
    TaintTexelView,
    TaintFeedback,
    TaintHud,
    TaintLeases,     ///< snapshots, gathers, plans, receipts held by the list
    TaintOther,
    TaintExact,      ///< a direct-eligible buffer was bound otherwise (the unit turns exact)
    TaintFeed,       ///< the feed differs from what was recorded, or a prepared draw
};

/// What the command processor attaches to a draw job.
struct KeptTag {
    KeptUnit* unit = nullptr;
    u32 pos = 0;
    u32 occ = 0;
};

} // namespace Vulkan
