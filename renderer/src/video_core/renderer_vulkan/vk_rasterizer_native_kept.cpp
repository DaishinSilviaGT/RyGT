// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// FEAT-SGT-081: kept units on the recorder (see vk_kept_unit.h).
//
// A unit the command processor expects to keep (keep_hint) is recorded into a command list of
// its own: the open list is ended before its first draw, its list is begun for reuse
// (SIMULTANEOUS_USE) with upload memory of its own, and nothing ends it inside the unit
// (ChunkFlushCheck waits). Anything recorded that a kept list can't hold (copies into mirrors,
// uploads, write-backs, queries, writes to guest memory, ...) taints it. At the unit's end the
// verdict says whether it is kept: the list is run as usual, and kept with what it uses (its
// upload memory, descriptor pools, buffers, pipeline owners, imported views).
//
// When a later occurrence's verdict names a kept copy and nothing it was recorded from has
// changed since (the stamps: pictures made or dropped, unmaps, buffer generations, imported
// views, samplers, pending uploads, the pictures' own dirty marks, fast-clear metadata), its
// list runs instead of the unit's draws, which then only apply their register deltas. What the
// draws would have noted is noted again (pictures' last use and writes, fast-clear metadata).
//
// A copy that is replaced is let go once the GPU has run it for the last time.

#include "video_core/renderer_vulkan/vk_rasterizer_native.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_kept_unit.h"
#include "video_core/buffer_cache/direct_memory.h"
#include "ryty_gpu/native/image_registry.h"
#include "common/logging/log.h"

namespace Vulkan {

namespace {
constexpr u64 KeptChunkBytes = 128 << 10; ///< a kept list's own upload memory (grows if needed)
constexpr u64 KeptIdleFrames = 600;       ///< a copy not run for this long is let go
constexpr size_t KeptMaxCopies = 768;      ///< copies alive at most (each holds 128 KB or more)
/// Set on the recorder thread: bindings made elsewhere (prepared draws' workers) are not noted.
thread_local bool t_kept_recorder = false;
} // namespace

struct NativeRenderer::KeptCopy {
    Native::Rhi::CommandList* list = nullptr;
    u64 seq = 0;
    u64 last_tick = 0;
    u64 last_frame = 0;
    u32 draws = 0;
    KeptUnit* unit = nullptr;
    u32 slot = 0;
    std::vector<Chunk> chunks;
    std::vector<vk::DescriptorPool> pools;
    std::vector<std::unique_ptr<Native::Rhi::Buffer>> keep;
    std::vector<std::shared_ptr<void>> imported_view_leases;
    std::vector<std::shared_ptr<const void>> owners;
    // Stamps.
    u64 images = 0, buffers = 0, views = 0, samplers = 0;
    std::vector<Native::ImageEntry*> entries;
    struct Write {
        const Native::ImageEntry* entry;
        DrawnRange range;
    };
    std::vector<Write> writes;
    std::vector<std::pair<VAddr, bool>> metas; ///< first look at each, and whether it was cleared
    /// FEAT-SGT-081 fed: per draw and stage, where its flattened words and its direct table lie
    /// in the copy's upload memory, and the table's slots read in place (with their bound size).
    struct Fed {
        u32 draw = 0, sw = 0;
        u8* flat = nullptr;
        u32 flat_bytes = 0;
        u32* table = nullptr;
        u32 table_bytes = 0;
        struct Slot {
            u32 slot, size;
        };
        std::vector<Slot> slots;
    };
    std::vector<Fed> fed;
    /// The mirrors and regions its draws read: CPU writes into them since stop a reuse.
    struct Range {
        VAddr base;
        u64 size;
        bool mirror;
    };
    std::vector<Range> ranges;
};

struct NativeRenderer::KeptState {
    enum class Mode : u8 { None, Recording, Skipping };
    Mode mode = Mode::None;
    KeptUnit* unit = nullptr;
    u32 occ = 0;
    u32 draws = 0;
    bool tainted = false;
    u32 taint = 0;
    bool own_splice = false;
    bool force_keep = false; ///< every copy of these words was busy: keep another
    KeptCopy* keeping = nullptr; ///< the copy Splice moves the list's resources into
    Native::Rhi::CommandList* list = nullptr; ///< the unit's own list (once begun)
    // The stream's upload memory set aside while the unit records into its own.
    std::vector<Chunk> saved_chunks;
    u64 saved_used = 0;
    bool chunks_swapped = false;
    u64 hud_commands = 0, hud_black_commands = 0;
    KeptCopy rec; ///< what the recording collects
    std::vector<std::unique_ptr<KeptCopy>> releasing;
    std::vector<KeptCopy*> live; ///< the copies in units' slots
    u64 last_sweep = 0;
    std::unordered_set<const Native::ImageEntry*> seen_entries;
    std::unordered_set<VAddr> seen_metas;
};

bool NativeRenderer::KeptHoldsList() const {
    return kept_active && !kept_state->tainted;
}

bool NativeRenderer::KeptForeignSplice() const {
    return kept_active && !kept_state->own_splice;
}

bool NativeRenderer::KeptTakesList() const {
    return kept_state && kept_state->keeping;
}

bool NativeRenderer::KeptStampsOk(const KeptCopy& copy, u32& failed) {
    const u64 images = registry->Generation() + unmap_generation.load(std::memory_order_acquire);
    if (images != copy.images) return failed = StampImages, false;
    if (buffer_generation != copy.buffers) return failed = StampBuffers, false;
    if (VideoCore::DirectMemory::ImportedViewEpoch() != copy.views) return failed = StampViews, false;
    if (samplers_dropped.load(std::memory_order_acquire) != copy.samplers) {
        return failed = StampSamplers, false;
    }
    if (registry->HasPendingUploads() || device->PendingImageInit()) {
        return failed = StampUploads, false;
    }
    for (const auto* entry : copy.entries) {
        if (entry->sources_dirty.load(std::memory_order_acquire) ||
            entry->needs_upload.load(std::memory_order_acquire) ||
            entry->rewrite != Native::ImageEntry::Rewrite::None || entry->stencil_clear_pending ||
            entry->gpu_rewritten.load(std::memory_order_acquire) > entry->rewrite_seen) {
            return failed = StampEntries, false;
        }
    }
    for (const auto& [address, cleared] : copy.metas) {
        if (cleared_meta.contains(address) != cleared) return failed = StampOther, false;
    }
    if (!KeptRangesClean(copy)) return failed = StampRanges, false;
    return true;
}

bool NativeRenderer::KeptCapturing() const {
    return t_kept_recorder && kept_state && kept_state->mode == KeptState::Mode::Recording &&
           !kept_state->tainted;
}

namespace {
template <class Copy>
auto& KeptFedOf(Copy& rec, u32 draw, u32 sw) {
    if (rec.fed.empty() || rec.fed.back().draw != draw || rec.fed.back().sw != sw) {
        rec.fed.push_back({});
        rec.fed.back().draw = draw;
        rec.fed.back().sw = sw;
    }
    return rec.fed.back();
}
} // namespace

void NativeRenderer::KeptNoteFlat(u32 sw, void* data, u32 bytes) {
    auto& k = *kept_state;
    auto& fed = KeptFedOf(k.rec, k.draws ? k.draws - 1 : 0, sw);
    if (fed.flat) return KeptTaintSlow(TaintFeed); // bound twice in one draw
    fed.flat = static_cast<u8*>(data);
    fed.flat_bytes = bytes;
}

void NativeRenderer::KeptNoteTable(u32 sw, void* data, u32 bytes) {
    auto& k = *kept_state;
    auto& fed = KeptFedOf(k.rec, k.draws ? k.draws - 1 : 0, sw);
    if (fed.table) return KeptTaintSlow(TaintFeed);
    fed.table = static_cast<u32*>(data);
    fed.table_bytes = bytes;
}

void NativeRenderer::KeptNoteSlot(u32 sw, u32 slot, bool direct, u32 size) {
    auto& k = *kept_state;
    if (!direct) {
        // Bound by descriptor at an address a later occurrence may not have: from now on the
        // unit's words hold these buffers' addresses.
        k.unit->exact.store(true, std::memory_order_relaxed);
        return KeptTaintSlow(TaintExact);
    }
    auto& fed = KeptFedOf(k.rec, k.draws ? k.draws - 1 : 0, sw);
    fed.slots.push_back({slot, size});
}

void NativeRenderer::KeptNoteRange(VAddr base, u64 size, bool mirror) {
    auto& k = *kept_state;
    if (k.mode != KeptState::Mode::Recording) return;
    for (const auto& range : k.rec.ranges) {
        if (range.base == base && range.size == size && range.mirror == mirror) return;
    }
    k.rec.ranges.push_back({base, size, mirror});
}

bool NativeRenderer::KeptRangesClean(const KeptCopy& copy) {
    if (copy.ranges.empty()) return true;
    SortRegionWrites();
    for (const auto& range : copy.ranges) {
        const std::vector<VAddr>* dirty = nullptr;
        if (range.mirror) {
            const Mirror* mirror = MirrorHolding(range.base, range.size);
            if (!mirror) return false;
            dirty = &mirror->dirty_pages;
        } else {
            const Region* region = RegionOver(range.base, range.size);
            if (!region) return false;
            dirty = &region->dirty_pages;
        }
        const VAddr low = range.base & ~VAddr{4095};
        const VAddr high = range.base + range.size;
        for (const VAddr page : *dirty) {
            if (page >= low && page < high) return false;
        }
    }
    return true;
}

// Walks the unit's feed for occurrence `occ` against the copy's fed places. Mode 0: checks
// that it fits; 1: writes it; 2: checks that it is what was recorded (at keep time).
bool NativeRenderer::KeptFeed(KeptCopy& copy, const KeptUnit& unit, u32 occ, u32& failed,
                              bool write) {
    return KeptFeedWalk(copy, unit, occ, failed, write ? 1 : 0);
}

bool NativeRenderer::KeptFeedMatches(const KeptCopy& copy, const KeptUnit& unit, u32 occ) {
    u32 failed = 0;
    return KeptFeedWalk(const_cast<KeptCopy&>(copy), unit, occ, failed, 2);
}

bool NativeRenderer::KeptFeedWalk(KeptCopy& copy, const KeptUnit& unit, u32 occ, u32& failed,
                                  int mode) {
    const auto& feed = unit.feed[occ & 3];
    auto* direct = r.buffer_cache.GetDirectMemory();
    size_t at = 0;
    size_t cursor = 0;
    u32 draw = 0;
    const auto shape = [&] { return failed = StampFeedShape, false; };
    while (at < feed.size()) {
        const u32 stage_count = feed[at++];
        for (u32 s = 0; s < stage_count; ++s) {
            if (at + 2 > feed.size()) return shape();
            const u32 sw = feed[at++];
            const u32 flat_count = feed[at++];
            if (at + flat_count + 1 > feed.size()) return shape();
            const u32* flat = feed.data() + at;
            at += flat_count;
            const u32 buffer_count = feed[at++];
            if (at + size_t{buffer_count} * 5 > feed.size()) return shape();
            const u32* buffers = feed.data() + at;
            at += size_t{buffer_count} * 5;
            while (cursor < copy.fed.size() && copy.fed[cursor].draw < draw) ++cursor;
            KeptCopy::Fed* fed = nullptr;
            for (size_t i = cursor; i < copy.fed.size() && copy.fed[i].draw == draw; ++i) {
                if (copy.fed[i].sw == sw) fed = &copy.fed[i];
            }
            if (!fed) continue; // the stage reads neither: nothing to feed
            if (fed->flat) {
                if (fed->flat_bytes != flat_count * sizeof(u32)) return shape();
                if (mode == 1) std::memcpy(fed->flat, flat, fed->flat_bytes);
                if (mode == 2 && std::memcmp(fed->flat, flat, fed->flat_bytes) != 0) return shape();
            }
            if (fed->slots.empty()) continue;
            if (!fed->table || !direct) return shape();
            for (const auto& slot : fed->slots) {
                const u32* source = nullptr;
                for (u32 b = 0; b < buffer_count && !source; ++b) {
                    if (buffers[b * 5] == slot.slot) source = buffers + b * 5;
                }
                if (!source || (slot.slot + 2) * 16 > fed->table_bytes) return shape();
                const VAddr base = source[1] | u64(source[2]) << 32;
                const u64 sharp_size = source[3] | u64(source[4]) << 32;
                u32* row = fed->table + (slot.slot + 1) * 4;
                if (mode == 2) {
                    if (row[0] != u32(base) || row[1] != u32(base >> 32)) return shape();
                    continue;
                }
                if (row[0] == u32(base) && row[1] == u32(base >> 32)) continue; // not moved
                const u64 size = KeptDirectSize(base, sharp_size);
                if (size == 0) return failed = StampFeedDirect, false;
                if (size != slot.size) return failed = StampFeedSize, false;
                if (mode == 1) {
                    row[0] = u32(base);
                    row[1] = u32(base >> 32);
                    row[2] = u32(size);
                    row[3] = 1u;
                }
            }
            if (mode == 1) {
                const u64 l1 = direct->L1Address();
                const u64 zero = direct->ZeroPageAddress();
                fed->table[0] = u32(l1);
                fed->table[1] = u32(l1 >> 32);
                fed->table[2] = u32(zero);
                fed->table[3] = u32(zero >> 32);
            }
        }
        ++draw;
    }
    if (draw != copy.draws) return shape();
    return true;
}
void NativeRenderer::KeptTaintSlow(u32 why) {
    auto& k = *kept_state;
    if (k.mode != KeptState::Mode::Recording) return;
    if (!k.tainted) {
        k.tainted = true;
        k.taint = why;
    }
}

void NativeRenderer::KeptNoteEntry(Native::ImageEntry* entry) {
    auto& k = *kept_state;
    if (k.mode != KeptState::Mode::Recording || !entry) return;
    if (k.seen_entries.insert(entry).second) k.rec.entries.push_back(entry);
}

void NativeRenderer::KeptNoteWrite(const Native::ImageEntry* entry, const DrawnRange* range) {
    auto& k = *kept_state;
    if (k.mode != KeptState::Mode::Recording || !entry) return;
    const DrawnRange r = range ? *range : DrawnRange{};
    for (const auto& w : k.rec.writes) {
        if (w.entry == entry && w.range.mip == r.mip && w.range.mips == r.mips &&
            w.range.layer == r.layer && w.range.layers == r.layers) {
            return;
        }
    }
    k.rec.writes.push_back({entry, r});
}

void NativeRenderer::KeptNoteMeta(VAddr address, bool cleared) {
    auto& k = *kept_state;
    if (k.mode != KeptState::Mode::Recording) return;
    if (k.seen_metas.insert(address).second) k.rec.metas.emplace_back(address, cleared);
}

void NativeRenderer::KeptNoteOwner(const std::shared_ptr<const void>& owner) {
    auto& k = *kept_state;
    if (k.mode != KeptState::Mode::Recording || !owner) return;
    if (std::ranges::find(k.rec.owners, owner) == k.rec.owners.end()) k.rec.owners.push_back(owner);
}

void NativeRenderer::KeptListAcquired(Native::Rhi::CommandList* list, bool deferred) {
    auto& k = *kept_state;
    if (k.mode != KeptState::Mode::Recording || k.tainted) return;
    if (k.list) return; // a second list in the unit: Splice tainted it
    if (!deferred || !device->SetReusable(list)) {
        KeptTaintSlow(TaintNotRing);
        return;
    }
    k.list = list;
}

void NativeRenderer::KeptBeginRecording(KeptUnit* unit, u32 occ) {
    auto& k = *kept_state;
    Stream& s = Ctx().stream;
    if (s.list) Splice(); // the unit's draws go into a list of their own
    k.mode = KeptState::Mode::Recording;
    k.unit = unit;
    k.occ = occ;
    k.draws = 0;
    k.tainted = false;
    k.taint = 0;
    k.list = nullptr;
    k.rec = KeptCopy{};
    k.seen_entries.clear();
    k.seen_metas.clear();
    k.rec.images = registry->Generation() + unmap_generation.load(std::memory_order_acquire);
    k.rec.buffers = buffer_generation;
    k.rec.views = VideoCore::DirectMemory::ImportedViewEpoch();
    k.rec.samplers = samplers_dropped.load(std::memory_order_acquire);
    k.hud_commands = Ctx().hud_stream.commands;
    k.hud_black_commands = Ctx().hud_black_stream.commands;
    // Its own upload memory: the stream's partial chunk waits until the unit's end.
    k.saved_chunks = std::move(s.chunks);
    k.saved_used = s.chunk_used;
    s.chunks.clear();
    s.chunk_used = 0;
    Chunk own;
    {
        std::scoped_lock chunk_lock{chunk_mutex};
        const auto fit = std::ranges::find_if(free_chunks, [](const Chunk& c) {
            return c.buffer && c.buffer->Size() == KeptChunkBytes;
        });
        if (fit != free_chunks.end()) {
            own = std::move(*fit);
            free_chunks.erase(fit);
        }
    }
    if (!own.buffer) {
        own.buffer = device->CreateBuffer({
            .size = KeptChunkBytes,
            .usage = Native::Rhi::BufferUsageStorage | Native::Rhi::BufferUsageUniform |
                     Native::Rhi::BufferUsageIndex | Native::Rhi::BufferUsageVertex |
                     Native::Rhi::BufferUsageIndirect | Native::Rhi::BufferUsageTransferSrc,
            .memory = Native::Rhi::MemoryKind::Upload,
            .name = "kept upload",
        });
    }
    if (own.buffer && own.buffer->Mapped()) {
        s.chunks.push_back(std::move(own));
    }
    k.chunks_swapped = true;
    kept_active = true;
}

void NativeRenderer::KeptRestoreChunks() {
    auto& k = *kept_state;
    if (!k.chunks_swapped) return;
    Stream& s = Ctx().stream;
    k.chunks_swapped = false;
    // What the unit's list still holds retires with it (Splice moved it to `retiring_chunks`,
    // or into the kept copy); the stream's own partial chunk comes back.
    if (!s.chunks.empty()) {
        std::scoped_lock chunk_lock{chunk_mutex};
        const u64 tick = r.scheduler.CurrentTick();
        for (auto& chunk : s.chunks) {
            chunk.retire_tick = tick;
            retiring_chunks.push_back(std::move(chunk));
        }
    }
    s.chunks = std::move(k.saved_chunks);
    s.chunk_used = k.saved_used;
    k.saved_chunks.clear();
}

void NativeRenderer::KeptEndRecording(bool keep_it) {
    auto& k = *kept_state;
    Stream& s = Ctx().stream;
    if (Ctx().hud_stream.commands != k.hud_commands ||
        Ctx().hud_black_stream.commands != k.hud_black_commands) {
        KeptTaintSlow(TaintHud);
    }
    if (s.fb_held) KeptTaintSlow(TaintFeedback);
    if (!s.pooled_snapshots.empty() || !s.gathers.empty() || !s.writeback_plan_leases.empty() ||
        !s.remembered_fill_receipts.empty() || !s.lds_readers.empty()) {
        KeptTaintSlow(TaintLeases);
    }
    const u64 images = registry->Generation() + unmap_generation.load(std::memory_order_acquire);
    if (images != k.rec.images || buffer_generation != k.rec.buffers ||
        samplers_dropped.load(std::memory_order_acquire) != k.rec.samplers) {
        KeptTaintSlow(TaintOther); // made or dropped inside the unit: the stamps would never match
    }
    bool clean = !k.tainted && k.list && s.list == k.list;
    // A copy of these words already kept (the verdict came before that copy was published).
    const u64 seq = k.unit->verdict_seq[k.occ & 3].load(std::memory_order_relaxed);
    u32 same = 0;
    for (u32 i = 0; i < KeptUnit::Copies; ++i) {
        if (k.unit->copies[i] && static_cast<KeptCopy*>(k.unit->copies[i])->seq == seq) ++same;
    }
    if (same >= (k.force_keep ? 2u : 1u)) keep_it = false;
    // FEAT-SGT-081 fed: what the GC feeds must be what was recorded.
    if (keep_it && clean) {
        k.rec.draws = k.draws;
        if (!KeptFeedMatches(k.rec, *k.unit, k.occ)) {
            KeptTaintSlow(TaintFeed);
            clean = false;
        }
    }
    if (k.tainted) {
        ++g_kept_stats.tainted;
        ++g_kept_stats.taint[std::min<u32>(k.taint, KeptRecorderStats::Taints - 1)];
    }
    if (clean && keep_it) {
        auto copy = std::make_unique<KeptCopy>(std::move(k.rec));
        copy->draws = k.draws;
        copy->seq = seq;
        k.keeping = copy.get();
        k.own_splice = true;
        Splice(); // runs the list now and moves what it uses into the copy
        k.own_splice = false;
        k.keeping = nullptr;
        // The copy takes a free slot, else the next one round.
        KeptUnit& u = *k.unit;
        u32 slot = KeptUnit::Copies;
        for (u32 i = 0; i < KeptUnit::Copies && slot == KeptUnit::Copies; ++i) {
            if (!u.copies[i]) slot = i;
        }
        if (slot == KeptUnit::Copies) {
            slot = u.next_victim++ % KeptUnit::Copies;
            KeptDrop(*static_cast<KeptCopy*>(u.copies[slot]));
        }
        copy->unit = &u;
        copy->slot = slot;
        copy->last_frame = frame;
        u.copy_seq[slot].store(copy->seq, std::memory_order_release);
        k.live.push_back(copy.get());
        u.copies[slot] = copy.release();
        if (k.live.size() > KeptMaxCopies) {
            // The one run longest ago goes.
            auto oldest = std::ranges::min_element(k.live, {}, &KeptCopy::last_frame);
            KeptDrop(**oldest);
        }
        ++g_kept_stats.kept;
        g_kept_stats.kept_draws += k.draws;
    } else {
        if (clean) ++g_kept_stats.discarded;
        if (s.list) {
            k.own_splice = true;
            Splice();
            k.own_splice = false;
        }
    }
    KeptRestoreChunks();
    k.mode = KeptState::Mode::None;
    k.unit = nullptr;
    k.list = nullptr;
    k.rec = KeptCopy{};
    kept_active = false;
}

void NativeRenderer::KeptTakeList(Stream& s, u64 tick) {
    auto& k = *kept_state;
    KeptCopy& copy = *k.keeping;
    copy.list = s.list;
    copy.last_tick = tick;
    device->Keep(s.list);
    copy.chunks = std::move(s.chunks);
    s.chunks.clear();
    s.chunk_used = 0;
    copy.pools = std::move(s.pools);
    s.pools.clear();
    copy.keep = std::move(s.keep);
    s.keep.clear();
    copy.imported_view_leases = std::move(s.imported_view_leases);
    s.imported_view_leases.clear();
}

void NativeRenderer::KeptRun(KeptCopy& copy) {
    Stream& s = Ctx().stream;
    if (s.list) Splice();
    r.scheduler.EndRendering();
    r.scheduler.CommandBuffer().executeCommands(StreamCmdOf(*copy.list));
    copy.last_tick = r.scheduler.CurrentTick();
    copy.last_frame = frame;
    // What its draws noted when they were recorded, noted again.
    for (auto* entry : copy.entries) entry->last_use.store(frame, std::memory_order_relaxed);
    for (const auto& w : copy.writes) {
        if (w.range.mips != 0) {
            WrittenRange(w.entry, w.range);
        } else {
            Written(w.entry);
        }
        registry->ForgetFillHistory(w.entry->info.guest_address, w.entry->info.guest_size,
                                    w.entry);
    }
    for (const auto& [address, cleared] : copy.metas) {
        known_meta.insert(address);
        cleared_meta.erase(address);
    }
}

void NativeRenderer::KeptDrop(KeptCopy& copy) {
    auto& k = *kept_state;
    KeptUnit& u = *copy.unit;
    u.copy_seq[copy.slot].store(0, std::memory_order_release);
    u.copies[copy.slot] = nullptr;
    std::erase(k.live, &copy);
    k.releasing.emplace_back(&copy);
}

void NativeRenderer::KeptCollect() {
    auto& k = *kept_state;
    if (frame >= k.last_sweep + 120) {
        k.last_sweep = frame;
        std::vector<KeptCopy*> idle;
        for (auto* copy : k.live) {
            if (copy->last_frame + KeptIdleFrames < frame) idle.push_back(copy);
        }
        for (auto* copy : idle) KeptDrop(*copy);
    }
    if (k.releasing.empty()) return;
    const u64 done = r.scheduler.GetWorkSemaphore()->KnownGpuTick();
    std::erase_if(k.releasing, [&](std::unique_ptr<KeptCopy>& copy) {
        if (copy->last_tick > done) return false;
        {
            std::scoped_lock chunk_lock{chunk_mutex};
            for (auto& chunk : copy->chunks) {
                chunk.retire_tick = copy->last_tick;
                retiring_chunks.push_back(std::move(chunk));
            }
            for (const auto pool : copy->pools) retiring_pools.emplace_back(copy->last_tick, pool);
        }
        if (auto* direct = r.buffer_cache.GetDirectMemory()) {
            direct->RetireLeasesAfterSplice(copy->imported_view_leases, copy->last_tick);
        }
        device->ReleaseKept(copy->list, {timeline.get(), copy->last_tick});
        ++g_kept_stats.released;
        return true;
    });
}

bool NativeRenderer::KeptDraw(const KeptTag& tag) {
    if (!kept_state) kept_state = new KeptState{};
    auto& k = *kept_state;
    if (tag.pos != 0) {
        if (k.unit != tag.unit || k.occ != tag.occ) return false;
        ++k.draws;
        if (k.mode == KeptState::Mode::Skipping) {
            ++g_kept_stats.reused_draws;
            return true;
        }
        return false;
    }
    t_kept_recorder = true;
    std::scoped_lock lock{mutex}; // as a draw: game threads change mappings under it
    // A unit begins. One left open (its end was not seen) ends now, not kept.
    if (k.mode == KeptState::Mode::Recording) KeptEndRecording(false);
    k.mode = KeptState::Mode::None;
    k.unit = tag.unit;
    k.occ = tag.occ;
    k.draws = 1;
    KeptCollect();
    KeptUnit& u = *tag.unit;
    const u64 v = u.verdict.load(std::memory_order_acquire);
    const bool have = (v >> 8) == u64(tag.occ);
    const u32 result = u32(v & 0xff);
    k.force_keep = false;
    if (have && result >= 1 && result <= KeptUnit::Copies) {
        const u64 seq = u.verdict_seq[tag.occ & 3].load(std::memory_order_relaxed);
        // FEAT-SGT-081 fed: a copy of these words the GPU is done with (its upload memory is
        // rewritten); with all of them still running, another is kept.
        KeptCopy* copy = nullptr;
        bool any = false;
        for (u32 i = 0; i < KeptUnit::Copies && !copy; ++i) {
            auto* c = static_cast<KeptCopy*>(u.copies[i]);
            if (!c || c->seq != seq) continue;
            any = true;
            if (r.scheduler.IsFree(c->last_tick)) copy = c;
        }
        u32 failed = 0;
        if (!any) {
            ++g_kept_stats.stale;
        } else if (!copy) {
            ++g_kept_stats.stamp_failed[StampFeedBusy];
            k.force_keep = true;
        } else if (!KeptStampsOk(*copy, failed) || !KeptFeed(*copy, u, tag.occ, failed, false)) {
            ++g_kept_stats.stamp_failed[failed];
        } else {
            KeptFeed(*copy, u, tag.occ, failed, true);
            KeptRun(*copy);
            k.mode = KeptState::Mode::Skipping;
            ++g_kept_stats.reused_units;
            ++g_kept_stats.reused_draws;
            return true;
        }
    } else if (!have) {
        ++g_kept_stats.late;
    }
    if ((have && result == KeptKeep) || k.force_keep ||
        (!have && u.keep_hint.load(std::memory_order_relaxed))) {
        KeptBeginRecording(tag.unit, tag.occ);
    }
    return false;
}

void NativeRenderer::KeptUnitEnd(KeptUnit* unit) {
    if (!kept_state) return;
    auto& k = *kept_state;
    if (k.unit != unit) return;
    std::scoped_lock lock{mutex};
    if (k.mode == KeptState::Mode::Recording) {
        const u64 v = unit->verdict.load(std::memory_order_acquire);
        const bool have = (v >> 8) == u64(k.occ);
        const bool keep_it = have && ((v & 0xff) == KeptKeep || k.force_keep);
        KeptEndRecording(keep_it);
    }
    k.mode = KeptState::Mode::None;
    k.unit = nullptr;
}

} // namespace Vulkan
