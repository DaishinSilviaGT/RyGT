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
        Add(me->clock_reads, 2);
    }
    WaitScope(const WaitScope&) = delete;
    WaitScope& operator=(const WaitScope&) = delete;

private:
    Bucket which = Turn;
    std::uint64_t start = 0;
};

/// A recorder's job, around its work.
class JobScope {
public:
    JobScope() {
        if (!On() || !Register(KindRecorder)) return;
        start = Ticks();
        t_state.in_job = true;
        t_state.job_start = start;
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
    }
    JobScope(const JobScope&) = delete;
    JobScope& operator=(const JobScope&) = delete;

private:
    std::uint64_t start = 0;
};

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
        if ((++t_state.look_seq[kind_ & 31] & 15) == 0) start = Ticks();
    }
    void Set(Lookup kind_) {
        kind = kind_;
    }
    ~LookupClock() {
        if (!slot) return;
        Add(slot->look[kind], 1);
        if (start != 0) {
            Add(slot->look_ticks[kind], Ticks() - start);
            Add(slot->look_sampled[kind], 1);
            Add(slot->clock_reads, 2);
        }
    }
    LookupClock(const LookupClock&) = delete;
    LookupClock& operator=(const LookupClock&) = delete;

private:
    Slot* slot = nullptr;
    Lookup kind = Lookups;
    std::uint64_t start = 0;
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
