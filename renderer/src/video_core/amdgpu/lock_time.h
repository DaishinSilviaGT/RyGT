// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

// FEAT-SGT-079 (SHADGT_RECORDER_B_LOCKTIME=1, test; off by default): where each recorder's wall
// time goes, to see what splitting the renderer's `mutex` could gain. Per recorder thread (any
// number, a slot each): waiting for its turn, waiting for `mutex`, holding it (the outermost hold
// of the recursive lock, split into coarse phases by the DIAG-SGT-023 scopes), the rest of its
// jobs, and waiting on its queue; the sequencer's busy and idle time; how long other threads
// (mapping changes, the rest) hold the lock and how long recorders waited behind each kind of
// holder; how long two or more recorders were in a job at once and a thread waited for the lock
// at all. Reported every 10 s as per-frame means. Counting changes nothing but this: when on, the
// lock is tried first, then taken as before. Off: one test of the switch (read once) per site, in
// Release too.

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <intrin.h>
#endif

namespace Native::LockTime {

/// Read at first use (as the other switches are), then a constant.
inline bool On() {
    static const bool on = [] {
        const char* env = std::getenv("SHADGT_RECORDER_B_LOCKTIME");
        return env && env[0] == '1';
    }();
    return on;
}

/// Who holds or waits: a recorder, the sequencer, a mapping change (OnUnmap / OnNewMapping), other.
enum Kind : std::uint8_t { KindOther, KindRecorder, KindSequencer, KindMapping, Kinds };
/// Wall-time buckets of a thread with a slot.
enum Bucket : std::uint8_t {
    Turn,      ///< DrawPipe::WaitTurn (its spin, its wait and the mark spin)
    StopWait,  ///< TurnWork / TurnStop waits (SHADGT_RECORDER_B_STOP=1 only)
    Yield,     ///< YieldToMappingChanges (SHADGT_UNMAP_HANDOFF=1 only): before the lock
    InJob,     ///< inside a job's work (the lock waits and holds in it included)
    QueueWait, ///< looking for or waiting on the DrawPipe queue with nothing to run
    SeqIdle,   ///< the sequencer waiting for commands
    SeqBusy,   ///< the sequencer replaying commands
    Buckets
};
/// Where `mutex` was taken.
enum Site : std::uint8_t {
    SiteDraw,     ///< RecordDraw
    SiteDispatch, ///< DispatchDirect / DispatchIndirect
    SiteFill,     ///< FillBuffer / CopyBuffer / InlineWrite
    SiteMapping,  ///< OnUnmap / OnNewMapping
    SiteLists,    ///< ParkListEnd / ResolveParkedEnds / ExecuteList / Splice
    SiteOther,    ///< FindDisplay, MakeSecondContext, BeginAhead, SnapshotBelow, DumpFrame, teardown
    Sites
};
/// Coarse phases inside the hold, from the DIAG-SGT-023 scope sites (PhaseOf in ordered_timing.h).
enum Phase : std::uint8_t {
    PhaseMap,       ///< region and mirror maps: make, refresh, sort writes, mirrors, drops, imports,
                    ///< gathers, snapshots, region plans, unmaps
    PhasePicture,   ///< targets, image preparation and making, registry finds, source refreshes,
                    ///< rewrites, write notes, display finds
    PhasePipeline,  ///< pipeline lookup (and build, when it builds in place)
    PhaseBinding,   ///< the binding phase's own time, prepared commits, long-set upkeep
    PhaseEmit,      ///< the encode phase (render pass, state, descriptors, the draw), Begin,
                    ///< splices, fills and copies
    PhaseWriteback, ///< write-backs before, flushes, global barriers
    /// The binding phase split further (the binding phase's own time, less these, stays "binding"):
    PhaseBindStages,   ///< BindStagesStable: the shaders' buffers, textures and samplers (untagged part)
    PhaseBindVertices, ///< ResolveVertexBuffers and ResolveIndices (untagged part)
    PhaseBindPass,     ///< a draw's feedback, depth-snapshot and pass decisions up to the binding end
    PhaseBindPrepared, ///< CommitPrepared and CommitPreparedVertices: binds the job thread made ahead
    Phases,
    PhaseNone = 0xff ///< the draw or dispatch total: its own time counts as "other"
};

/// The stage lookups by how they were answered (SHADGT_RECORDER_B_LOCKTIME=1; FEAT-SGT-079 lookups
/// split). Timed ones (one in 16, inclusive of what they call) and counted-only outcomes.
enum Lookup : std::uint8_t {
    BufMemoHit,    ///< a shader buffer answered by the recorder's bind memo (PERF-SGT-457)
    BufNotEligible,///< not memo-eligible (written, special program, unbounded, ...): full path
    BufNoEntry,    ///< eligible, no entry for it: full path
    BufStale,      ///< an entry, but its generations, cut or size no longer hold: full path
    GuestFresh,    ///< GuestBuffer answered by the context's memo (OPT-003 / PERF-SGT-120)
    GuestStale,    ///< GuestBuffer: the memo had the range, but stale or dirty: full lookup
    GuestLookup,   ///< GuestBuffer: no memo entry for the range: full lookup
    TexNull,       ///< an empty T# bound empty, no lookup
    TexNoMemo,     ///< not memo-eligible (more than 4 bindings, ...): registry lookup
    TexMiss,       ///< memo slot holds another T# or its generation moved: registry lookup
    TexQuiet,      ///< memo hit, nothing pending on the picture: no picture work
    TexHitBusy,    ///< memo hit, picture work checked or done (rewrite, sources, uploads, twin)
    LoopBuffers,   ///< one BindBuffers call (a stage's buffers)
    LoopTextures,  ///< one BindTextures call (a stage's textures and samplers)
    BufRouteHit,   ///< answered by the route memo (SHADGT_BUFFER_MEMO_ROUTE): GuestBuffer still asked
    BufGuestCall,  ///< a shader buffer's GuestBuffer call (in the buffer lookups' time, both ways)
    BufDirect,     ///< outcome (counted only): read in place through the page table (D3)
    BufView,       ///< outcome: an imported view (read in place)
    BufGuest,      ///< outcome: GuestBuffer (region, mirror or in place)
    /// FEAT-SGT-079 (BUFMEMO): the no-entry lookups by how the full path bound them ...
    NoEntryCopy,   ///< GuestBuffer copying a small buffer (PERF-SGT-462)
    NoEntryMirror, ///< GuestBuffer for a mirrored read
    NoEntryGuest,  ///< GuestBuffer otherwise (a region, in place, a snapshot)
    NoEntryView,   ///< an imported view (stored: a first use, or its entry was replaced)
    NoEntryDirect, ///< the page table (D3)
    NoEntryNone,   ///< nothing bound through those (empty, failed)
    /// ... whether the same address and key were looked up before (any recorder), ...
    RepeatSameFrame, ///< earlier this frame
    RepeatLastSelf,  ///< last frame, by this thread
    RepeatLastOther, ///< last frame, by another thread
    RepeatOlder,     ///< two or more frames ago
    RepeatNever,     ///< not seen (or its shadow slot was taken)
    NoEntryPerFrame, ///< ... and those in GT7's per-frame memory or a listed in-place range
    /// The route memo's misses and stores (SHADGT_BUFFER_MEMO_ROUTE).
    RouteStaleEpoch, ///< an entry, but the generations or the cut moved
    RouteStaleCopy,  ///< an entry, but the small-copy decision or the menus' limit changed
    RouteStored,     ///< a route remembered
    RouteNoStore,    ///< GuestBuffer-bound but not remembered (a mirror was asked for, ...)
    RouteEvictLive,  ///< a route remembered over another current one
    ViewEvictLive,   ///< an imported-view entry stored over another current one
    RouteChecked,    ///< a route hit run the whole way instead, to compare (its own kind, not "no entry")
    ViewStaleSmall,  ///< an imported-view entry current but at or under the small-copy limit
    /// What the memos are validated by, seen moving by this thread between its eligible lookups.
    MovedBufferGeneration, ///< regions or mirrors made, merged or dropped, pages marked (OPT-003)
    MovedUnmapGeneration,  ///< unmaps and new mappings
    MovedViewEpoch,        ///< imported views made or dropped
    MovedCut,              ///< the end of GT7's per-frame memory
    Lookups
};
inline constexpr std::uint32_t kTimedLookups = BufDirect;

/// FEAT-SGT-079 (ordered1, same switch; counting only): what a recorder's job did that another
/// recorder or the sequencer could observe, or that must happen in job order. A bit per kind, set
/// at the site that does it (after its early returns), in a job only. Hard kinds first; from
/// OrdStamp on, shared writes that commute (a newer stamp wins, a table insert under its own lock).
enum OrderedBit : std::uint8_t {
    OrdRegion,        ///< a region made or taken out of the map
    OrdMirror,        ///< a mirror made or erased
    OrdGeneration,    ///< buffer_generation / buffer_hard_generation bumped
    OrdRegistry,      ///< a picture made or evicted, a registry change noted (its generation)
    OrdView,          ///< a view made (the entry's view list grows)
    OrdPipeline,      ///< a new pipeline key in the shared cache (graphics or compute)
    OrdSampler,       ///< a sampler made
    OrdPending,       ///< pending CPU writes sorted, pending mirrors taken to be made
    OrdWriteback,     ///< a write-back queued for the frame
    OrdPicture,       ///< picture state: rewrite, stencil clear, marked stale, rewrite seen
    OrdCopy,          ///< a copy, fill, update, clear, blit or resolve recorded
    OrdBarrier,       ///< a pipeline barrier recorded (layout changes are recorded as these)
    OrdGlobalBarrier, ///< GlobalBarrierWith (the stream's resource-recording serial moved)
    OrdTake,          ///< region or mirror pages taken: guest bytes written into them, dirty pages cleared
    OrdStamp,         ///< commutes: last-use stamps applied (HitApply, a registry find's hit)
    OrdSamplerBook,   ///< commutes: the sampler lookup line and epoch stamp (sampler memo miss)
    OrdSharedSet,     ///< commutes: a long-lived descriptor set put in the shared table
    OrdPictureCheck,  ///< commutes: a layer check's frame mark or posted check (LayersRewritten)
    OrdMirrorQueue,   ///< commutes: a range queued for a mirror (made later, in MakePendingMirrors)
    OrdBits
};
inline constexpr std::uint32_t kOrdHard = (1u << OrdStamp) - 1;
/// The hard kinds that are GPU work recorded into the job's own list (no book or picture change).
inline constexpr std::uint32_t kOrdRecorded = 1u << OrdCopy | 1u << OrdBarrier | 1u << OrdGlobalBarrier;
/// The job kinds, as bits (a job that ran none is "other", one that ran two "mixed").
enum JobKind : std::uint8_t { JobDraw, JobDispatchDirect, JobDispatchIndirect, JobFill, JobKindBits };
/// Report rows: the four kinds, other, mixed.
inline constexpr std::uint32_t kJobRows = JobKindBits + 2;
/// Classes: no bit, commuting bits only, any hard bit.
inline constexpr std::uint32_t kOrdClasses = 3;
/// LayersRewritten outcomes: read only, checked (frame mark or post), marked stale.
inline constexpr std::uint32_t kLayerOutcomes = 3;
/// Binding repeats against the previous push on the same recorder: buffer slots same / all,
/// image slots same / all, sets same / all / not comparable, pushes with every set the same / all,
/// compares timed (one in 64) / their ticks.
enum Repeat : std::uint8_t {
    RepBufSame, RepBufAll, RepImgSame, RepImgAll, RepSetSame, RepSetAll, RepSetNoKey,
    RepPushSame, RepPushAll, RepTimed, RepTicks, Repeats
};

/// The ordered1 counts of a slot (written by its thread only, as the rest).
struct OrderedCounts {
    using C = std::atomic<std::uint64_t>;
    std::array<C, kJobRows * kOrdClasses> jobs{}, ticks{}, net{}; ///< [row * 3 + class]
    std::array<C, kOrdClasses * Phases> phase{};                   ///< [class * Phases + phase]
    std::array<C, OrdBits> bit_jobs{}, bit_ticks{}, bit_events{}, emit_jobs{}, pipe_jobs{}, look_bit{};
    std::array<C, 64> scope_jobs{}; ///< jobs that entered each DIAG-SGT-023 site
    /// Lookups that did ordered work, by class [c * Lookups + kind]: 0 commuting only, 1 hard but
    /// recorded GPU work only (copies, barriers), 2 a book or picture change. Count, sampled ticks.
    std::array<C, 3 * Lookups> look_wrote{}, look_wrote_ticks{}, look_wrote_sampled{};
    std::array<C, kLayerOutcomes> layer{};
    std::array<C, Repeats> repeat{};
    /// Hard jobs whose hard kinds are recorded GPU work only (kOrdRecorded): count, ticks, net.
    std::array<C, 3> recorded_only{};
    C notes{0}; ///< counting operations (for the overhead estimate)
};

inline std::uint64_t Ticks() {
    return __rdtsc();
}

/// One thread's counts. Each is written by its own thread only (a plain add); the report reads
/// them and keeps the last values it saw, so nothing is ever reset.
struct alignas(64) Slot {
    std::atomic<std::uint8_t> kind{KindOther};
    std::atomic<std::uint8_t> owner{0xff}; ///< recorders: the DrawPipe owner (0 first, 1 second)
    std::atomic<std::uint64_t> handle{0}; ///< for the report's CPU-time read (0: none)
    std::array<std::atomic<std::uint64_t>, Buckets> t{};
    /// Lock waits and holds by site; [1] in a job, [0] outside one.
    std::array<std::array<std::atomic<std::uint64_t>, Sites>, 2> wait{}, hold{};
    std::array<std::atomic<std::uint64_t>, Kinds> waited_behind{}; ///< lock waits by the holder's kind
    std::array<std::atomic<std::uint64_t>, Phases> phase{};
    std::atomic<std::uint64_t> stop_in_hold{0}; ///< StopWait while holding `mutex` (also in hold)
    std::atomic<std::uint64_t> stop_in_job{0};  ///< StopWait in a job (also in InJob)
    std::atomic<std::uint64_t> yield_in_job{0}; ///< Yield in a job (also in InJob)
    std::atomic<std::uint64_t> holds{0}, waits{0}, jobs{0}, clock_reads{0}, shared_ops{0};
    std::atomic<std::uint64_t> runs{0}; ///< recorders: runs ended (leave or end items, the turn handed over)
    /// The sequencer: time in ReplayMerged waiting for a list or a mark of an owner (in busy).
    std::atomic<std::uint64_t> seq_follow{0};
    /// Stage lookups (see Lookup): counts, and the ticks and number of the sampled ones.
    std::array<std::atomic<std::uint64_t>, Lookups> look{};
    std::array<std::atomic<std::uint64_t>, Lookups> look_ticks{}, look_sampled{};
    OrderedCounts ord{}; ///< FEAT-SGT-079 (ordered1)
};

/// Threads with no slot (game threads changing mappings, the rest): shared totals by kind.
struct alignas(64) Shared {
    std::array<std::atomic<std::uint64_t>, Kinds> wait{}, hold{}, holds{};
    std::array<std::array<std::atomic<std::uint64_t>, Kinds>, Kinds> waited_behind{}; ///< [waiter][holder]
};

struct alignas(64) Overlap {
    std::atomic<std::uint32_t> count{0};
    std::atomic<std::uint64_t> since{0};
    std::atomic<std::uint64_t> total{0};
};

inline constexpr std::size_t kSlots = 16;
inline std::array<Slot, kSlots> g_slots{};
/// FEAT-SGT-079 (views2): jobs ended by slot, [0] with no command recorded into the recorder's own
/// ring, [1] with one (a recorder whose [1] stays 0 has no emit watch: its rings' counts are void).
inline std::array<std::array<std::atomic<std::uint64_t>, 2>, kSlots> g_job_emit{};
inline std::atomic<std::uint32_t> g_slot_count{0};
inline std::atomic<std::uint64_t> g_slots_refused{0};
inline Shared g_shared{};
inline Overlap g_jobs{};    ///< recorders in a job: time with 2 or more
inline Overlap g_waiting{}; ///< threads waiting for `mutex`: time with 1 or more (then one holds it)
inline std::atomic<std::uint8_t> g_holder_kind{Kinds};
inline std::atomic<std::uint64_t> g_frames{0};
/// Set by the renderer: a handle for the calling thread the report can read CPU time with.
inline std::atomic<std::uint64_t (*)()> g_thread_handle{nullptr};

struct ThreadState {
    Slot* slot = nullptr;
    bool refused = false;
    std::uint8_t kind = KindOther;
    std::uint8_t hold_kind = KindOther; ///< the kind of this thread's outermost hold
    bool in_job = false;
    std::uint64_t job_start = 0;
    std::uint32_t depth = 0; ///< `mutex` holds (recursive)
    std::uint64_t hold_start = 0;
    std::uint8_t hold_site = 0;
    std::uint64_t phase_last = 0;
    std::array<std::uint8_t, 32> phase_stack{};
    std::uint32_t phase_depth = 0;
    std::array<std::uint32_t, 32> look_seq{}; ///< one lookup in 16 is timed, by its first kind
    /// ordered1: this job's bits, the bits since the innermost lookup began, the job kinds, the
    /// sites entered, the bits set in the emit and pipeline phases, the job's lock and stop waits,
    /// the slot's phase totals at the job's start, ordered notes made.
    std::uint32_t job_bits = 0;
    std::uint32_t scope_bits = 0;
    std::uint8_t job_kinds = 0;
    std::uint64_t job_sites = 0;
    std::uint32_t emit_bits = 0, pipe_bits = 0;
    std::uint64_t job_wait = 0;
    std::array<std::uint64_t, Phases> job_phase{};
    std::uint64_t events = 0;
    std::uint32_t look_depth = 0;
    std::uint32_t repeat_seq = 0;
    /// FEAT-SGT-079 (views2): this job's first hard bit and first book bit were seen; a command
    /// was recorded into the recorder's own ring in this job (its emit watch).
    bool hard_seen = false, book_seen = false, emitted = false;
    /// FEAT-SGT-079 (free1, SHADGT_RECORDER_B_FREE=1): the job is a free candidate (a draw);
    /// the mutex-only reads it made (FreeRead bits); its first hard bit and that bit's phase.
    bool free_cand = false;
    std::uint64_t free_reads = 0;
    std::uint8_t first_bit = 0xff, first_phase = 0;
};
inline thread_local ThreadState t_state;

inline void Add(std::atomic<std::uint64_t>& c, std::uint64_t v) {
    c.store(c.load(std::memory_order_relaxed) + v, std::memory_order_relaxed);
}

/// Gives the calling thread a slot (recorders, the sequencer); then only fills in a missing handle.
inline Slot* Register(Kind kind, std::uint8_t owner = 0xff) {
    ThreadState& s = t_state;
    if (s.slot) {
        if (s.slot->handle.load(std::memory_order_relaxed) == 0) {
            if (auto* get = g_thread_handle.load(std::memory_order_relaxed)) {
                s.slot->handle.store(get(), std::memory_order_relaxed);
            }
        }
        return s.slot;
    }
    if (s.refused) return nullptr;
    s.kind = kind;
    const std::uint32_t at = g_slot_count.fetch_add(1, std::memory_order_relaxed);
    if (at >= kSlots) {
        s.refused = true;
        g_slots_refused.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    s.slot = &g_slots[at];
    s.slot->kind.store(kind, std::memory_order_relaxed);
    s.slot->owner.store(owner, std::memory_order_relaxed);
    if (auto* get = g_thread_handle.load(std::memory_order_relaxed)) {
        s.slot->handle.store(get(), std::memory_order_relaxed);
    }
    return s.slot;
}

inline void Enter(Overlap& o, std::uint32_t at, std::uint64_t now) {
    if (o.count.fetch_add(1, std::memory_order_acq_rel) + 1 == at) o.since.store(now, std::memory_order_relaxed);
}
inline void Leave(Overlap& o, std::uint32_t at, std::uint64_t now, std::uint64_t own_start) {
    if (o.count.fetch_sub(1, std::memory_order_acq_rel) == at) {
        // Not before this thread's own start: another may not have stored its `since` yet.
        std::uint64_t from = o.since.load(std::memory_order_relaxed);
        if (from < own_start) from = own_start;
        if (now > from) o.total.fetch_add(now - from, std::memory_order_relaxed);
    }
}

/// A wait of a thread with a slot, timed into a bucket.
class WaitScope {
public:
    explicit WaitScope(Bucket bucket) {
        if (!On() || !t_state.slot) return;
        which = bucket;
        start = Ticks();
    }
    ~WaitScope() {
        if (start == 0) return;
        const std::uint64_t took = Ticks() - start;
        ThreadState& s = t_state;
        Slot* me = s.slot;
        Add(me->t[which], took);
        if (which == StopWait) {
            if (s.depth != 0) Add(me->stop_in_hold, took);
            if (s.in_job) Add(me->stop_in_job, took);
        } else if (which == Yield && s.in_job) {
            Add(me->yield_in_job, took);
        }
        if (s.in_job && which != Turn) s.job_wait += took; // ordered1: net of stop and yield waits
        Add(me->clock_reads, 2);
    }
    WaitScope(const WaitScope&) = delete;
    WaitScope& operator=(const WaitScope&) = delete;

private:
    Bucket which = Turn;
    std::uint64_t start = 0;
};

/// FEAT-SGT-079 (free1, SHADGT_RECORDER_B_FREE=1 with the switch above; stage 1, counting only:
/// nothing changes what a job does). Draws are the free candidates; at the job's end each is
/// classed by what it did (ordered1) and by the state only `mutex` protects that it touched: the
/// DIAG-SGT-023 sites g_free_site_mask names (entered at all), and the marks NoteFreeRead sets
/// where a site passes its per-job early tests. Values 2 and 3 (skip the turn, skip `mutex`) are
/// not built and count as 1.
inline char FreeAsked() {
    static const char value = [] {
        const char* env = std::getenv("SHADGT_RECORDER_B_FREE");
        return env && env[0] >= '1' && env[0] <= '9' ? env[0] : '\0';
    }();
    return value;
}
inline bool FreeOn() {
    return FreeAsked() != '\0' && On();
}
/// FEAT-SGT-079 (free2, SHADGT_RECORDER_B_CONVERT=1, test; off by default): the conversions that
/// change a path rather than a type: shared counters and flags a draw moves take an atomic
/// read-modify-write (the write clock, the arena counters, the per-frame drop flag), so two
/// recorders with no lock would not lose or repeat one. The turn and `mutex` stay on. Off: today's
/// load-then-store, counted by the free1 line where it is shared.
inline bool FreeConvert() {
    static const bool on = [] {
        const char* env = std::getenv("SHADGT_RECORDER_B_CONVERT");
        return env && env[0] == '1';
    }();
    return on;
}
/// State only `mutex` protects, met past a site's own early tests (or no site of its own).
enum FreeRead : std::uint8_t {
    // one plain value each: made per-thread or atomic, they would stop counting
    FreeTexClamp,      ///< VideoCore::g_texture_extent_clamp, a global set per draw (draw.cpp)
    FreeBindHash,      ///< g_bind_hash, a global set per stage bind (DIAG-SGT-003)
    FreeHudFlag,       ///< Begin: temporal.hud_batch_open
    FreeDropFlag,      ///< DropDuePerFrameRegions: per_frame_drop_due
    FreeAheadCounters, ///< AheadCommit: arena.stale / arena.bound
    FreeEasyEnd,
    // shared books and picture state
    FreeTextureFlags = FreeEasyEnd, ///< a texture memo hit's quiet test: plain rewrite / stencil / rewrite_seen
    FreeMirrorStamp,   ///< a buffer memo hit stamped in place (no hit run open)
    FreeRewriteFlags,  ///< ApplyRewrite: plain rewrite / stencil_clear_pending
    FreeRewriteWork,   ///< ApplyRewrite past them
    FreeNewList,       ///< Begin past its open-list test
    FreeTargetsOffMemo,///< ResolveTargets with no memo answer
    FreeWritebacksWork,///< WritebacksBefore with GPU writes
    FreePrepareWork,   ///< PrepareImages past its no-work test
    FreeLongSetsWork,  ///< LongSetsUpkeep past its empty test
    FreeDropDue,       ///< DropDuePerFrameRegions with a drop due
    FreeMirrorDirty,   ///< RefreshMirror with dirty pages
    FreeHudClose,      ///< Begin closing the HUD batch
    FreePictureWritten,///< free2: the write clock's load-then-store (NextWriteVersion) without CONVERT
    FreeFillHistory,   ///< NoteWrites: the registry's fill history forgotten (not read past)
    FreeCpuWriteback,  ///< NoteWrites: a colour target's CPU write-back test (not read past)
    FreeWritebackQueued, ///< QueueWriteback: the shared write-back list
    FreePipelineFull,  ///< the pipeline lookup past its shared try (LookupMutex; install not read)
    FreeLongSetsUnlocked, ///< a long set found or stored with long_sets_mutex not held
    FreeDownstreamHooks,  ///< free2: S8's way back applied at a use (S8Restale; not read past)
    FreeLayerCheck,    ///< free3: LayersRewritten applied a change (MarkStale); the no-change call is unmarked
    FreeMirrorLive,    ///< free2: MirrorHolding answered from the live mirror index (no view answer)
    FreeMirrorCandidate, ///< free2 (unused since free3): the not-mirrored path is own locks and commuting
    FreeViewCheck,     ///< free2: a view's check against the live index (S10, S11, S13, S16; rebuild or sample); check-only
    FreeRegionWork,    ///< free2: RefreshRegion with dirty pages or held marks
    FreeMirrorIntents, ///< free2: V1Emit with mirror intents to hand on (MapEmit not read)
    FreeSnapshotUnread,///< free2: SnapshotRange's protection slow path or sparse copy (not read)
    FreeImportWork,    ///< free2: Import past its own memo (a new span view or a coverage miss)
    FreeHudOpen,       ///< free2: a HUD draw opens or extends the batch (other recorders branch on it)
    FreeRegionLive,    ///< free3: a region lookup or walk answered from the live index (no view answer)
    FreeWritebackRead, ///< free3: QueueWriteback of a picture already queued (the shared list read only)
    FreeReads
};
/// free2: the batch that converts each mark (0: work found, which makes the job not free and stays).
inline constexpr std::array<std::uint8_t, FreeReads> kFreeBatch{
    1, 1, 1, 1, 1,                         // clamp, bind hash, HUD flag, drop flag, arena counters
    2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0,    // texture flags .. HUD close
    2, 0, 0, 0, 0, 0, 0,                   // picture written .. S8 way back (batch 3's are work now)
    0, 4, 4, 4, 0, 0, 4, 0, 0, 4, 0};      // layer check .. write-back read
/// The marks of batches 1 to k ([k]). The sites left in kMutexOnlySites are all work: never left out.
inline constexpr std::array<std::uint64_t, 5> kFreeBatchMask = [] {
    std::array<std::uint64_t, 5> m{};
    for (std::uint32_t k = 1; k < 5; ++k)
        for (std::uint32_t i = 0; i < FreeReads; ++i)
            if (kFreeBatch[i] != 0 && kFreeBatch[i] <= k) m[k] |= std::uint64_t{1} << i;
    return m;
}();
inline constexpr std::uint64_t kFreeEasy = kFreeBatchMask[1];
/// free3: our own checks against the live index: still run and counted by mark, but a job they
/// touch is not counted as touched for them (B's sequencer-side answer check is their successor).
inline constexpr std::uint64_t kFreeCheckOnly = std::uint64_t{1} << FreeViewCheck;
struct FreeCounts {
    using C = std::atomic<std::uint64_t>;
    /// net ticks: ordered1's net (the job's time less its stop, yield and lock waits)
    C cand_jobs{}, cand_net{}, clean_jobs{}, clean_net{}, easy_jobs{}, easy_net{}, all_jobs{}, all_net{};
    C cand_draw_only{}, draw_only_not_cand{}; ///< cross-check with ordered1's draw row
    std::array<C, 3> cls_jobs{}, cls_net{};               ///< candidates by ordered1 class
    std::array<C, OrdBits> hard_bit{};                    ///< hard candidates by their first hard bit
    std::array<C, Phases + 1> hard_phase{};               ///< ... by its phase (Phases: none)
    std::array<C, 64> site_jobs{};                        ///< freed-class candidates by site entered
    std::array<C, FreeReads> read_jobs{};                 ///< ... by mark
    C touched_jobs{}, touched_net{};                      ///< ... that touched any mutex-only state
    /// ... whose only touch but the one-value marks is this site / this mark (what its fix frees)
    std::array<C, 64> sole_site{}, sole_site_net{};
    std::array<C, FreeReads> sole_read{}, sole_read_net{};
    /// by recorder slot: all jobs, freed-class clean, clean but for the one-value marks (net ticks)
    std::array<C, 16> slot_all{}, slot_clean{}, slot_easy{};
    /// all jobs: copies/barriers only (ordered1's recorded_only), and of them with a global barrier
    /// (GlobalBarrierWith runs FlushWritebacks: passes.cpp), jobs and net ticks.
    C ro_jobs{}, ro_net{}, ro_gb_jobs{}, ro_gb_net{};
    /// free2: freed-class jobs clean once batches 1 to k ([k]) are converted, jobs and net ticks
    std::array<C, 5> excl_jobs{}, excl_net{};
};
inline FreeCounts g_free{};
/// The DIAG-SGT-023 sites that read or write state only `mutex` protects, counted when entered
/// (set by the report from ordered_timing.h's inventory).
inline std::atomic<std::uint64_t> g_free_site_mask{0};
inline void MarkFreeCandidate(bool draw) {
    if (!FreeOn()) return;
    ThreadState& s = t_state;
    if (s.in_job) s.free_cand = draw;
}
inline void NoteFreeRead(FreeRead what) {
    if (!FreeOn()) return;
    ThreadState& s = t_state;
    if (s.in_job && s.free_cand) s.free_reads |= std::uint64_t{1} << what;
}

/// A recorder's job, around its work.
class JobScope {
public:
    JobScope() {
        if (!On() || !Register(KindRecorder)) return;
        start = Ticks();
        ThreadState& s = t_state;
        s.in_job = true;
        s.job_start = start;
        // FEAT-SGT-079 (ordered1): this job's classification starts empty.
        s.job_bits = 0;
        s.scope_bits = 0;
        s.job_kinds = 0;
        s.job_sites = 0;
        s.emit_bits = s.pipe_bits = 0;
        s.job_wait = 0;
        s.hard_seen = s.book_seen = s.emitted = false; // FEAT-SGT-079 (views2)
        s.free_cand = false, s.free_reads = 0, s.first_bit = 0xff, s.first_phase = Phases; // FEAT-SGT-079 (free1)
        for (std::uint32_t p = 0; p < Phases; ++p) s.job_phase[p] = s.slot->phase[p].load(std::memory_order_relaxed);
        Enter(g_jobs, 2, start);
    }
    ~JobScope() {
        if (start == 0) return;
        const std::uint64_t now = Ticks();
        Leave(g_jobs, 2, now, start);
        ThreadState& s = t_state;
        s.in_job = false;
        Add(s.slot->t[InJob], now - start);
        Add(s.slot->jobs, 1);
        Add(s.slot->clock_reads, 2);
        Add(s.slot->shared_ops, 2);
        Classify(s, now - start);
    }
    JobScope(const JobScope&) = delete;
    JobScope& operator=(const JobScope&) = delete;

private:
    /// FEAT-SGT-079 (ordered1): the job by kind and class, with the same ticks InJob took (so the
    /// classes add up to `jobs` and InJob exactly), net of its lock and stop waits.
    static void Classify(ThreadState& s, std::uint64_t took) {
        OrderedCounts& o = s.slot->ord;
        const std::uint32_t kinds = s.job_kinds;
        const std::uint32_t row = kinds == 0 ? JobKindBits
                                  : (kinds & (kinds - 1)) != 0 ? JobKindBits + 1
                                                               : std::uint32_t(std::countr_zero(kinds));
        const std::uint32_t cls = (s.job_bits & kOrdHard) ? 2 : s.job_bits ? 1 : 0;
        Add(o.jobs[row * kOrdClasses + cls], 1);
        Add(o.ticks[row * kOrdClasses + cls], took);
        Add(o.net[row * kOrdClasses + cls], took > s.job_wait ? took - s.job_wait : 0);
        if (cls == 2 && (s.job_bits & kOrdHard & ~kOrdRecorded) == 0) {
            Add(o.recorded_only[0], 1);
            Add(o.recorded_only[1], took);
            Add(o.recorded_only[2], took > s.job_wait ? took - s.job_wait : 0);
        }
        for (std::uint32_t p = 0; p < Phases; ++p) {
            const std::uint64_t now = s.slot->phase[p].load(std::memory_order_relaxed);
            if (now != s.job_phase[p]) Add(o.phase[cls * Phases + p], now - s.job_phase[p]);
        }
        for (std::uint32_t b = s.job_bits; b != 0; b &= b - 1) {
            const std::uint32_t k = std::countr_zero(b);
            Add(o.bit_jobs[k], 1);
            Add(o.bit_ticks[k], took);
        }
        for (std::uint32_t b = s.emit_bits; b != 0; b &= b - 1) Add(o.emit_jobs[std::countr_zero(b)], 1);
        for (std::uint32_t b = s.pipe_bits; b != 0; b &= b - 1) Add(o.pipe_jobs[std::countr_zero(b)], 1);
        for (std::uint64_t b = s.job_sites; b != 0; b &= b - 1) Add(o.scope_jobs[std::countr_zero(b)], 1);
        Add(o.notes, 4 + Phases);
        g_job_emit[std::size_t(s.slot - g_slots.data())][s.emitted ? 1 : 0].fetch_add(1, std::memory_order_relaxed); // views2
        if (FreeOn()) ClassifyFree(s, cls, took); // FEAT-SGT-079 (free1)
    }
    static void ClassifyFree(const ThreadState& s, std::uint32_t cls, std::uint64_t took) {
        FreeCounts& f = g_free;
        const auto add = [](std::atomic<std::uint64_t>& c, std::uint64_t v) { c.fetch_add(v, std::memory_order_relaxed); };
        const std::uint64_t net = took > s.job_wait ? took - s.job_wait : 0;
        const std::size_t slot = std::size_t(s.slot - g_slots.data()) & 15;
        add(f.all_jobs, 1), add(f.all_net, net), add(f.slot_all[slot], net);
        const bool draw_only = s.job_kinds == (1u << JobDraw);
        if (draw_only && !s.free_cand) add(f.draw_only_not_cand, 1);
        if (cls == 2 && (s.job_bits & kOrdHard & ~kOrdRecorded) == 0) {
            add(f.ro_jobs, 1), add(f.ro_net, net);
            if (s.job_bits & (1u << OrdGlobalBarrier)) add(f.ro_gb_jobs, 1), add(f.ro_gb_net, net);
        }
        if (!s.free_cand) return;
        add(f.cand_jobs, 1), add(f.cand_net, net);
        if (draw_only) add(f.cand_draw_only, 1);
        add(f.cls_jobs[cls], 1), add(f.cls_net[cls], net);
        if (cls == 2) {
            if (s.first_bit < OrdBits) add(f.hard_bit[s.first_bit], 1);
            add(f.hard_phase[s.first_phase <= Phases ? s.first_phase : Phases], 1);
            return;
        }
        const std::uint64_t sites = s.job_sites & g_free_site_mask.load(std::memory_order_relaxed);
        for (std::uint64_t b = sites; b != 0; b &= b - 1) add(f.site_jobs[std::countr_zero(b)], 1);
        for (std::uint64_t b = s.free_reads; b != 0; b &= b - 1) add(f.read_jobs[std::countr_zero(b)], 1);
        const std::uint64_t reads = s.free_reads & ~kFreeCheckOnly; // FEAT-SGT-079 (free3)
        if (sites != 0 || reads != 0) {
            add(f.touched_jobs, 1), add(f.touched_net, net);
        } else {
            add(f.clean_jobs, 1), add(f.clean_net, net), add(f.slot_clean[slot], net);
        }
        for (std::uint32_t k = 1; k < 5; ++k) {
            if (sites == 0 && (reads & ~kFreeBatchMask[k]) == 0) {
                add(f.excl_jobs[k], 1), add(f.excl_net[k], net);
            }
        }
        const std::uint64_t hard_reads = reads & ~kFreeEasy;
        if (sites == 0 && hard_reads == 0) {
            add(f.easy_jobs, 1), add(f.easy_net, net), add(f.slot_easy[slot], net);
        } else if (std::popcount(sites) + std::popcount(hard_reads) == 1) {
            if (sites) {
                add(f.sole_site[std::countr_zero(sites)], 1), add(f.sole_site_net[std::countr_zero(sites)], net);
            } else {
                add(f.sole_read[std::countr_zero(hard_reads)], 1), add(f.sole_read_net[std::countr_zero(hard_reads)], net);
            }
        }
    }

    std::uint64_t start = 0;
};

/// FEAT-SGT-079 (views2): where in its job a recorder's first hard bit, and its first book bit (a
/// hard bit that is no recorded GPU work), were set: [book][innermost phase, Phases: none][a
/// command recorded into its own ring before it in the job].
inline std::array<std::atomic<std::uint64_t>, 2 * (Phases + 1) * 2> g_first_hard{};
inline std::array<std::atomic<std::uint64_t>, 2 * OrdBits> g_first_bit{}; ///< [book][bit]
/// FEAT-SGT-079 (stamps1): GlobalBarrierWith in a job: [0] skipped as a repeat (PERF-SGT-447), [1]
/// recorded. The ordered1 bit is set on entry either way.
inline std::array<std::atomic<std::uint64_t>, 2> g_global_barrier{};
inline void NoteGlobalBarrier(bool recorded) {
    if (!On() || !t_state.in_job) return;
    g_global_barrier[recorded ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
}
/// FEAT-SGT-079 (views2): the recorders' rings' emit watch (set with the switch on): a command
/// recorded in this job.
inline void NoteEmit() {
    ThreadState& s = t_state;
    if (s.in_job) s.emitted = true;
}

/// FEAT-SGT-079 (ordered1): the calling thread's job did ordered work of this kind. Off, or
/// outside a recorder's job (the sequencer, game threads, job threads ahead): nothing.
inline void NoteOrdered(OrderedBit bit) {
    if (!On()) return;
    ThreadState& s = t_state;
    if (!s.in_job) return;
    const std::uint32_t m = 1u << bit;
    if ((m & kOrdHard) != 0 && (!s.hard_seen || (!s.book_seen && (m & kOrdRecorded) == 0))) {
        // FEAT-SGT-079 (views2): the first such bit of the job, by phase and emitted-before.
        const std::uint32_t d = s.phase_depth < s.phase_stack.size() ? s.phase_depth : std::uint32_t(s.phase_stack.size());
        const std::uint32_t p = d != 0 && s.phase_stack[d - 1] < Phases ? s.phase_stack[d - 1] : Phases;
        const auto note = [&](std::uint32_t book) {
            g_first_hard[(book * (Phases + 1) + p) * 2 + (s.emitted ? 1 : 0)].fetch_add(1, std::memory_order_relaxed);
            g_first_bit[book * OrdBits + bit].fetch_add(1, std::memory_order_relaxed);
        };
        if (!s.hard_seen) s.hard_seen = true, note(0), s.first_bit = std::uint8_t(bit), s.first_phase = std::uint8_t(p); // free1
        if (!s.book_seen && (m & kOrdRecorded) == 0) s.book_seen = true, note(1);
    }
    s.job_bits |= m;
    s.scope_bits |= m;
    ++s.events;
    // In the emit or pipeline phase anywhere on the scope stack (a barrier in a nested scope
    // during encode counts as emit).
    const std::uint32_t depth = s.phase_depth < s.phase_stack.size() ? s.phase_depth : std::uint32_t(s.phase_stack.size());
    for (std::uint32_t i = 0; i < depth; ++i) {
        const std::uint8_t p = s.phase_stack[i];
        if (p == PhaseEmit) s.emit_bits |= m;
        else if (p == PhasePipeline) s.pipe_bits |= m;
    }
    Add(s.slot->ord.bit_events[bit], 1);
    Add(s.slot->ord.notes, 1);
}

/// FEAT-SGT-079 (ordered1): the job is (also) of this kind.
inline void NoteJobKind(JobKind kind) {
    if (!On()) return;
    ThreadState& s = t_state;
    if (s.in_job) s.job_kinds |= std::uint8_t(1u << kind);
}

/// FEAT-SGT-079 (ordered1): a DIAG-SGT-023 site entered in a job (its kind: a draw, dispatch or
/// fill total names the job's kind).
inline void NoteSite(std::uint32_t site) {
    ThreadState& s = t_state;
    if (!s.in_job || site >= 64) return;
    s.job_sites |= std::uint64_t{1} << site;
}

/// FEAT-SGT-079 (ordered1): the ordered bits set between Begin and Finish (nested scopes see
/// their own; the outer one sees them too).
struct OrderedWatch {
    std::uint32_t saved = 0;
    bool on = false;
    void Begin() {
        ThreadState& s = t_state;
        if (!s.in_job) return;
        on = true;
        saved = s.scope_bits;
        s.scope_bits = 0;
    }
    /// The bits set since Begin (0: none, or not in a job).
    std::uint32_t Finish() {
        if (!on) return 0;
        on = false;
        ThreadState& s = t_state;
        const std::uint32_t bits = s.scope_bits;
        s.scope_bits = saved | bits;
        return bits;
    }
};

/// FEAT-SGT-079 (ordered1): a LayersRewritten outcome (0 read only, 1 checked, 2 marked stale).
inline void NoteLayer(std::uint32_t outcome) {
    ThreadState& s = t_state;
    if (!s.slot || outcome >= kLayerOutcomes) return;
    Add(s.slot->ord.layer[outcome], 1);
}

/// FEAT-SGT-079 (ordered1): a binding-repeat count. FEAT-SGT-079 (views1): global, the pushes run on the binder
/// thread too, which is in no job and has no slot.
inline std::array<std::atomic<std::uint64_t>, Repeats> g_repeat{};
inline void NoteRepeat(Repeat what, std::uint64_t n) {
    g_repeat[what].fetch_add(n, std::memory_order_relaxed);
}

/// The renderer's `mutex` (a recursive mutex: a site that is another lock does not compile),
/// taken for the scope as std::scoped_lock takes it; timed when on.
class Lock {
    using Mutex = std::recursive_mutex;

public:
    Lock(Mutex& mutex, Site site) : m{mutex} {
        if (!On()) {
            m.lock();
            return;
        }
        Acquire(site);
    }
    ~Lock() {
        if (timed) Release();
        m.unlock();
    }
    Lock(const Lock&) = delete;
    Lock& operator=(const Lock&) = delete;

private:
    void Acquire(Site site) {
        ThreadState& s = t_state;
        timed = true;
        if (s.depth++ != 0) {
            m.lock(); // a nested hold: only the outermost one is timed
            return;
        }
        // The holder's kind for this hold: a slot's own kind, else mapping or other by the site.
        s.hold_kind = s.slot ? s.kind : site == SiteMapping ? std::uint8_t{KindMapping} : std::uint8_t{KindOther};
        const std::uint64_t from = Ticks();
        std::uint64_t got = from;
        if (!m.try_lock()) {
            const std::uint8_t holder = g_holder_kind.load(std::memory_order_relaxed);
            Enter(g_waiting, 1, from);
            m.lock();
            got = Ticks();
            Leave(g_waiting, 1, got, from);
            const std::uint64_t took = got - from;
            if (Slot* me = s.slot) {
                Add(me->wait[s.in_job][site], took);
                if (s.in_job) s.job_wait += took; // ordered1: class time net of lock waits
                if (holder < Kinds) Add(me->waited_behind[holder], took);
                Add(me->waits, 1);
                Add(me->clock_reads, 1);
                Add(me->shared_ops, 2);
            } else {
                g_shared.wait[s.hold_kind].fetch_add(took, std::memory_order_relaxed);
                if (holder < Kinds) {
                    g_shared.waited_behind[s.hold_kind][holder].fetch_add(took, std::memory_order_relaxed);
                }
            }
        }
        g_holder_kind.store(s.hold_kind, std::memory_order_relaxed);
        s.hold_start = got;
        s.hold_site = site;
        s.phase_last = got;
        if (s.slot) Add(s.slot->clock_reads, 1);
    }
    void Release() {
        ThreadState& s = t_state;
        if (--s.depth != 0) return;
        const std::uint64_t now = Ticks();
        g_holder_kind.store(Kinds, std::memory_order_relaxed);
        const std::uint64_t held = now - s.hold_start;
        if (Slot* me = s.slot) {
            if (s.phase_depth != 0 && s.phase_depth <= s.phase_stack.size()) {
                const std::uint8_t p = s.phase_stack[s.phase_depth - 1];
                if (p < Phases) Add(me->phase[p], now - s.phase_last);
            }
            Add(me->hold[s.in_job][s.hold_site], held);
            Add(me->holds, 1);
            Add(me->clock_reads, 1);
        } else {
            g_shared.hold[s.hold_kind].fetch_add(held, std::memory_order_relaxed);
            g_shared.holds[s.hold_kind].fetch_add(1, std::memory_order_relaxed);
        }
        s.phase_last = now;
    }

    Mutex& m;
    bool timed = false;
};

/// A DIAG-SGT-023 scope entered or left: while `mutex` is held, time goes to the innermost scope's
/// phase (exclusive of the scopes inside it); time in a scope with no phase stays "other".
inline void PhaseEnter(std::uint8_t phase) {
    ThreadState& s = t_state;
    if (!s.slot) return;
    if (s.phase_depth < s.phase_stack.size()) {
        if (s.depth != 0) {
            const std::uint64_t now = Ticks();
            if (s.phase_depth != 0 && s.phase_stack[s.phase_depth - 1] < Phases) {
                Add(s.slot->phase[s.phase_stack[s.phase_depth - 1]], now - s.phase_last);
            }
            s.phase_last = now;
            Add(s.slot->clock_reads, 1);
        }
        s.phase_stack[s.phase_depth] = phase;
    }
    ++s.phase_depth; // past the stack: counted, not stacked
}
inline void PhaseLeave() {
    ThreadState& s = t_state;
    if (!s.slot || s.phase_depth == 0) return;
    if (s.phase_depth <= s.phase_stack.size() && s.depth != 0) {
        const std::uint64_t now = Ticks();
        if (s.phase_stack[s.phase_depth - 1] < Phases) {
            Add(s.slot->phase[s.phase_stack[s.phase_depth - 1]], now - s.phase_last);
        }
        s.phase_last = now;
        Add(s.slot->clock_reads, 1);
    }
    --s.phase_depth;
}

/// The sequencer's stretches: idle (waiting for commands) and busy (replaying them).
class SeqScope {
public:
    explicit SeqScope(Bucket bucket) {
        if (!On() || !Register(KindSequencer)) return;
        which = bucket;
        start = Ticks();
    }
    ~SeqScope() {
        if (start == 0) return;
        Add(t_state.slot->t[which], Ticks() - start);
        Add(t_state.slot->clock_reads, 2);
    }
    SeqScope(const SeqScope&) = delete;
    SeqScope& operator=(const SeqScope&) = delete;

private:
    Bucket which = SeqIdle;
    std::uint64_t start = 0;
};

/// A coarse phase of its own (not a DIAG-SGT-023 site), marked only when the switch is on.
class PhaseScope {
public:
    explicit PhaseScope(Phase phase) {
        if (!On()) return;
        PhaseEnter(phase);
        on = true;
    }
    ~PhaseScope() {
        if (on) PhaseLeave();
    }
    PhaseScope(const PhaseScope&) = delete;
    PhaseScope& operator=(const PhaseScope&) = delete;

private:
    bool on = false;
};

/// The sequencer's waits inside ReplayMerged: Wait() at each spin, Done() when it goes on.
struct FollowClock {
    std::uint64_t from = 0;
    void Wait() {
        if (from == 0 && On() && t_state.slot) from = Ticks();
    }
    void Done() {
        if (from == 0) return;
        Add(t_state.slot->seq_follow, Ticks() - from);
        Add(t_state.slot->clock_reads, 2);
        from = 0;
    }
};

/// A recorder ended a run (its leave or end item): the turn goes to the other owner.
inline void NoteRun() {
    if (On() && t_state.slot) Add(t_state.slot->runs, 1);
}

/// A stage lookup, counted by the kind it ends as (Set), one in 16 timed (inclusive).
class LookupClock {
public:
    explicit LookupClock(Lookup kind_) {
        if (!On()) return;
        slot = t_state.slot;
        if (!slot) return;
        kind = kind_;
        watch.Begin(); // FEAT-SGT-079 (ordered1)
        // The stage loops hold the lookups: a lookup is outermost when no other lookup holds it.
        nests = kind_ != LoopBuffers && kind_ != LoopTextures;
        if (nests) outer = t_state.look_depth++ == 0;
        if ((++t_state.look_seq[kind_ & 31] & 15) == 0) start = Ticks();
    }
    void Set(Lookup kind_) {
        kind = kind_;
    }
    ~LookupClock() {
        if (!slot) return;
        const std::uint64_t took = start != 0 ? Ticks() - start : 0;
        Add(slot->look[kind], 1);
        if (start != 0) {
            Add(slot->look_ticks[kind], took);
            Add(slot->look_sampled[kind], 1);
            Add(slot->clock_reads, 2);
        }
        // FEAT-SGT-079 (ordered1): did the lookup do ordered work (its own and what it called)?
        if (nests) --t_state.look_depth;
        if (const std::uint32_t bits = watch.Finish()) {
            OrderedCounts& o = slot->ord;
            const std::uint32_t hard = bits & kOrdHard;
            const std::uint32_t at = (hard == 0 ? 0 : (hard & ~kOrdRecorded) == 0 ? 1 : 2) * Lookups + kind;
            Add(o.look_wrote[at], 1);
            if (start != 0) {
                Add(o.look_wrote_ticks[at], took);
                Add(o.look_wrote_sampled[at], 1);
            }
            if (outer) {
                for (std::uint32_t b = bits; b != 0; b &= b - 1) Add(o.look_bit[std::countr_zero(b)], 1);
            }
        }
        Add(slot->ord.notes, 2);
    }
    LookupClock(const LookupClock&) = delete;
    LookupClock& operator=(const LookupClock&) = delete;

private:
    Slot* slot = nullptr;
    Lookup kind = Lookups;
    std::uint64_t start = 0;
    OrderedWatch watch{};
    bool nests = false, outer = false;
};

/// An outcome, counted only.
inline void NoteLookup(Lookup kind) {
    if (On() && t_state.slot) Add(t_state.slot->look[kind], 1);
}

/// FEAT-SGT-079 (BUFMEMO): the memo-eligible shader-buffer lookups by address and key, with the
/// frame and the slot that last looked one up (any recorder; one slot a hash, a newer one takes
/// it). Counting only: made at the first use with the switch on.
struct alignas(16) SeenEntry {
    std::atomic<std::uint64_t> tag{0};
    std::atomic<std::uint64_t> at{0}; ///< frame << 8 | slot
};
inline constexpr std::size_t kSeen = std::size_t{1} << 16;
/// Notes the lookup; with `classify`, says when the same one was looked up before.
inline Lookup NoteSeen(std::uint64_t tag, std::uint64_t frame, bool classify) {
    static SeenEntry* const seen = new SeenEntry[kSeen];
    ThreadState& s = t_state;
    if (!s.slot) return RepeatNever;
    const std::uint64_t me = std::uint64_t(s.slot - g_slots.data());
    SeenEntry& e = seen[(tag * 0x9E3779B97F4A7C15ull) >> 48];
    Lookup kind = RepeatNever;
    if (classify && e.tag.load(std::memory_order_relaxed) == tag) {
        const std::uint64_t at = e.at.load(std::memory_order_relaxed);
        const std::uint64_t then = at >> 8;
        kind = then == frame       ? RepeatSameFrame
               : then + 1 == frame ? ((at & 0xff) == me ? RepeatLastSelf : RepeatLastOther)
                                   : RepeatOlder;
    }
    e.tag.store(tag, std::memory_order_relaxed);
    e.at.store(frame << 8 | me, std::memory_order_relaxed);
    return kind;
}

inline void NoteFrame() {
    if (On()) g_frames.fetch_add(1, std::memory_order_relaxed);
}

} // namespace Native::LockTime
