// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <vector>
#include <condition_variable>
#include <chrono>
#include <deque>
#include <unordered_map>
#include <functional>
#include <mutex>
#include <thread>

#include "common/types.h"
#include "common/unique_function.h"

namespace AmdGpu {

/// DIAG-GT7-005 (SHADGT_NATIVE_AB=1 or SHADGT_DIAG_RECORDER_PARTS=1): the recorder thread's time
/// while it runs jobs, by part. Each part counts its own time only (a draw inside a draw job is
/// the draw's); the time waiting for jobs is not counted.
namespace RecorderParts {
enum class Part : u32 {
    Jobs,       ///< jobs outside the parts below (copies, waits, events...)
    DrawJobs,   ///< a draw or dispatch job around the renderer's draw: registers, selection
    Draws,      ///< the native renderer's draws
    Dispatches, ///< and dispatches
    Labels,     ///< label and fence writes
    Dmas,       ///< DMA copies
    Splices,    ///< native lists run in the scheduler's command buffer
    Submits,    ///< scheduler flushes and submits (around the splices)
    Uploads,    ///< image uploads and inits before the work (PrepareImages)
    WriteBacks, ///< pictures written back to guest memory (NAT-112)
    GpuWaits,   ///< waits for the GPU (scheduler Wait)
    Ahead,      ///< PERF-GT7-008: lists begun while the recorder waits for jobs
    Count,
};
inline constexpr u32 PartCount = static_cast<u32>(Part::Count);
#ifdef SHADGT_DIAGNOSTICS
bool On();
/// The recorder runs jobs from here to the end of the scope (Jobs until a part starts).
class Running {
public:
    Running() noexcept;
    ~Running();
    Running(const Running&) = delete;
    Running& operator=(const Running&) = delete;

private:
    bool active;
};
/// A part, from here to the end of the scope (nothing outside Running, or on other threads).
class Scope {
public:
    explicit Scope(Part part) noexcept;
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Part previous{};
    bool active;
};
/// This thread's nanoseconds by part since the last call.
std::array<u64, PartCount> Take();
#else
// Without diagnostics the parts are never timed (several scopes a draw, each a call).
constexpr bool On() {
    return false;
}
class Running {
public:
    Running() noexcept = default;
    Running(const Running&) = delete;
    Running& operator=(const Running&) = delete;
};
class Scope {
public:
    explicit constexpr Scope(Part) noexcept {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};
inline std::array<u64, PartCount> Take() {
    return {};
}
#endif
} // namespace RecorderParts

/// PERF-031: the second stage of the GPU command processor. The command thread (stage A) keeps
/// decoding PM4 and the register file; the work that records Vulkan commands and touches the
/// buffer and texture caches (draws, dispatches, copies, fences) runs here, in submission
/// order, on the recorder thread (stage B). Anything else that needs the rasterizer drains the
/// pipe first, so the caches only ever have one user.
///
/// Design after the two-stage pipeline of the Bloodborne PC port (bbport, GPL-2.0-or-later,
/// https://github.com/deadinside28/bloodborne_pc, docs/parallel_gpu.md); written for shadGT.
class DrawPipe {
public:
    using Work = Common::UniqueFunction<void>;
    /// PERF-067: work done for a job on the buffer stage thread before the recorder runs it;
    /// false when the recorder must have run the job before the stage goes on.
    using Prepare = Common::UniqueFunction<bool>;

    /// PERF-067: how a job orders against the buffer stage running ahead of the recorder.
    enum class JobKind : u8 {
        Barrier, ///< Changes what later jobs read (memory, caches): the stage waits for it.
        Neutral, ///< Reads and writes nothing later jobs' buffer work depends on.
    };

    /// `thread_init` runs first on the recorder thread (thread name, thread-local state).
    static constexpr size_t DefaultMaxPending = 4096;
    /// The idle hook is installed before starting the recorder, avoiding a
    /// setter race. It runs before sleeping and excludes a concurrent Drain.
    explicit DrawPipe(std::function<void()> thread_init,
                      size_t max_pending = DefaultMaxPending,
                      std::function<void()> idle_hook = {});
    ~DrawPipe();

    DrawPipe(const DrawPipe&) = delete;
    DrawPipe& operator=(const DrawPipe&) = delete;

    /// Queues work behind everything pushed before it. Waits while `max_pending` jobs are queued.
    void Push(Work&& work);
    /// PERF-067: the same, with the job's kind and the work the buffer stage does for it first
    /// (only with the stage on; otherwise `prepare` is dropped and the recorder does it all).
    void Push(Work&& work, JobKind kind, Prepare&& prepare = {}, Work&& order = {});

    /// DIAG-114: the recorder's recent waits for work (longer than 50 us).
    struct Idle {
        std::chrono::steady_clock::time_point from;
        std::chrono::steady_clock::time_point to;
    };
    std::vector<Idle> RecentIdle();

    /// R5: runs first on each stage worker thread, with the worker's index.
    static inline void (*worker_init)(u32 index) = nullptr;

    /// PERF-067: whether the buffer stage thread runs (SHADGT_BUFFER_STAGE=1).
    bool HasStage() const noexcept {
        return stage_enabled;
    }

    /// DIAG-069: what the next barrier job pushed from this thread is (a static string).
    static void SetPushTag(const char* tag) noexcept {
        push_tag = tag;
    }

    /// FEAT-SGT-079: the number of the job the calling thread is recording: the game-command
    /// thread's count of the jobs it queued (they reach the recorder in that order). 0: none.
    static u64 JobNumber() noexcept {
        return t_job_number;
    }
    /// FEAT-SGT-079: what a thread without a job is running: 1 the recorder's idle hook, 2 urgent
    /// work, 3 another thread, 4 the recorder between two jobs.
    static u32 JobWhere() noexcept {
        return t_job_where;
    }
    /// FEAT-SGT-079 (SHADGT_RECORDER_B_QUEUE): whether the calling thread runs a leave or end item,
    /// which carries the number of the job it goes before but is not part of that job.
    static bool JobItem() noexcept {
        return t_job_item;
    }
    /// FEAT-SGT-079 (free3, SHADGT_RECORDER_B_VALIDATE=1): run on the recorder thread at the end of each
    /// job, its number still set (the answer records' hand-over). Null with the switch off: a relaxed
    /// load a job.
    static inline std::atomic<void (*)()> job_end_hook{nullptr};
    /// FEAT-SGT-079: a thread that records a job for the recorder takes the job's number.
    static void SetJobNumber(u64 number, u64 info = 0) noexcept {
        t_job_number = number;
        t_job_info = info;
    }
    /// FEAT-SGT-079 (SHADGT_RECORDER_B_NUMBERS=1): what the command thread noted for each job as
    /// it queued it: the kind of work (1 a draw of the first owner, 2 of the second, 3 a
    /// dispatch, 4 a label write, 5 a copy, 6 another record, 7 a safe record, 8 a command from
    /// another thread; 0 unknown) and its chunk number, which goes up at every change of owner
    /// (everything but a second owner's draw is the first owner's).
    static void EnableJobInfo() {
        if (!job_info) {
            job_before = std::make_unique<std::atomic<u64>[]>(JobInfoSize);
            job_info = std::make_unique<std::atomic<u64>[]>(JobInfoSize);
            job_ahead = std::make_unique<std::atomic<u64>[]>(JobInfoSize);
        }
    }
    /// FEAT-SGT-079 (SHADGT_RECORDER_B_AHEAD, counted in turn): the command thread marks a draw that
    /// begins a pass (its tag's place 0) before queueing it.
    static void SetPushPassFirst(bool first) noexcept {
        push_pass_first = first;
    }
    /// FEAT-SGT-079: how many jobs of other owners lie between job `number` and its anchor, the
    /// last job before it that is not a draw inside a pass after its first (0: it could not start
    /// before any other owner's job; it waits for none). Bits 32 on: the anchor's kind (1 a pass's
    /// first draw, 2 a dispatch, 3 any other job). Noted by the command thread with the job.
    static u64 JobAheadOf(u64 number) noexcept {
        return job_ahead && number ? job_ahead[number & (JobInfoSize - 1)].load(std::memory_order_relaxed) : 0;
    }
    /// FEAT-SGT-079: the command thread's books of the jobs that could run ahead, since the last call.
    struct AheadBooks {
        u64 jobs{}, pass_first{}, dispatches{}, other_serial{}, after_anchor{}; ///< jobs by kind
        u64 could_jobs{}, could_runs{};          ///< jobs and runs with other owners' jobs after their anchor
        u64 available{}, available_max{};        ///< those jobs at each such run's start, in all and the most
        std::array<u64, 3> available_hist{};     ///< runs by them: 1-15, 16-47, 48 or more
        std::array<u64, 3> anchor_kind{};        ///< such runs by their anchor's kind (pass first, dispatch, other)
        /// Sampled by the recorder at such a run's first job, before its turn: the other owners'
        /// jobs after the anchor not done yet (what it could overlap), in all, the most, runs with
        /// none, and runs by them 1-15, 16-47, 48 or more.
        u64 remaining_runs{}, remaining{}, remaining_max{}, remaining_none{};
        std::array<u64, 3> remaining_hist{};
    };
    static AheadBooks TakeAheadBooks();
    /// FEAT-SGT-079: SHADGT_RECORDER_B_LOCKS=1 with SHADGT_RECORDER_B_QUEUE=1 (the books are kept).
    static bool AheadBooksOn();
    /// FEAT-SGT-079 (recorder thread `me`, before its turn for job `number`): what it could overlap.
    static void NoteAheadStart(u32 me, u64 number) noexcept;
    /// FEAT-SGT-079 (SHADGT_RECORDER_B_MAP): an owner's jobs done when the calling recorder thread
    /// sampled run `run` at its start (NoteAheadStart, before the turn); false: no such sample.
    static bool AheadRunDone(u64 run, u32 owner, u64& done) noexcept {
        if (t_ahead_run != run || owner >= t_ahead_done.size()) {
            return false;
        }
        done = t_ahead_done[owner];
        return true;
    }
    /// FEAT-SGT-079: how many jobs of an owner (0 the first, 1 the second) the command thread
    /// queued before job `number`. Noted by the command thread with the job.
    static u64 OwnerJobsBefore(u32 owner, u64 number) noexcept {
        if (!job_before || number == 0) {
            return 0;
        }
        const u64 second = job_before[number & (JobInfoSize - 1)].load(std::memory_order_relaxed);
        return owner ? second : number - 1 - second;
    }
    /// FEAT-SGT-079: the owners there are books for, and how far back (in job numbers) the books
    /// OwnerJobsBefore reads still hold.
    static u32 OwnerCount() noexcept {
        return static_cast<u32>(std::tuple_size_v<decltype(jobs_done)>);
    }
    static constexpr u64 JobBooksWindow() noexcept {
        return JobInfoSize;
    }
    /// FEAT-SGT-079 (KEEPS): whether those books are kept (EnableJobInfo).
    static bool JobBooksOn() noexcept {
        return job_before != nullptr;
    }
    /// FEAT-SGT-079: how many of an owner's jobs have been recorded. Each thread counts the jobs
    /// it finishes; a second owner's job the recorder kept is counted by the recorder (and in
    /// OwnerJobsKept: one thread writing the other's count, which must go before overlap).
    static u64 OwnerJobsDone(u32 owner) noexcept {
        return jobs_done[owner].load(std::memory_order_acquire);
    }
    static void NoteOwnerJobDone(u32 owner) noexcept {
        const u64 done = jobs_done[owner].fetch_add(1, std::memory_order_release) + 1;
        if (!owner_open[owner].load(std::memory_order_relaxed)) {
            owner_mark[owner].store(done, std::memory_order_release);
        }
    }
    static void NoteOwnerJobKept() noexcept {
        NoteOwnerJobDone(1);
        jobs_kept.fetch_add(1, std::memory_order_relaxed);
    }
    /// FEAT-SGT-079 (SHADGT_RECORDER_B_NUMBERS=2): an owner's mark: how many of its jobs are
    /// recorded with every list they left published. Written only by the owner's thread: after
    /// it publishes a list, and after a job of its own ends with no list open. It does not
    /// move while the owner has a list open.
    static u64 OwnerMark(u32 owner) noexcept {
        return owner_mark[owner].load(std::memory_order_acquire);
    }
    /// FEAT-SGT-079: whether an owner has a list open (its mark stands still meanwhile).
    static bool OwnerListOpen(u32 owner) noexcept {
        return owner_open[owner].load(std::memory_order_relaxed);
    }
    static void SetOwnerListOpen(u32 owner, bool open) noexcept {
        owner_open[owner].store(open, std::memory_order_relaxed);
        if (!open) {
            owner_mark[owner].store(jobs_done[owner].load(std::memory_order_relaxed),
                                    std::memory_order_release);
        }
    }
    /// FEAT-SGT-079 (SHADGT_RECORDER_B_LATE_PUBLISH, test): when the list the second thread
    /// holds back is due (steady clock, ns); 0 while none is held.
    static u64 LateListDue() noexcept {
        return late_list_due.load(std::memory_order_acquire);
    }
    static void SetLateListDue(u64 due) noexcept {
        late_list_due.store(due, std::memory_order_release);
    }
    static u64 TakeOwnerJobsKept() noexcept {
        return jobs_kept.exchange(0, std::memory_order_relaxed);
    }
    static void SetPushWork(u32 work) noexcept {
        push_work = work;
    }
    /// FEAT-SGT-079: the number of the last job the recorder took from the queue.
    static u64 JobsTaken() noexcept {
        return jobs_taken.load(std::memory_order_relaxed);
    }
    static u64 JobInfoOf(u64 number) noexcept {
        return job_info ? job_info[number & (JobInfoSize - 1)].load(std::memory_order_relaxed) : 0;
    }
    static u64 JobInfo() noexcept {
        return t_job_info;
    }
    static u64 JobChunk() noexcept {
        return t_job_info >> 8;
    }
    static u32 JobWork() noexcept {
        return static_cast<u32>(t_job_info & 0xff);
    }

    /// FEAT-SGT-079 (SHADGT_RECORDER_B_OWN_LISTS=1): called on the recorder thread before every
    /// job, before the idle hook and before urgent work.
    void SetBeforeWork(std::function<void()> hook) {
        before_work = std::move(hook);
        before_work_on.store(true, std::memory_order_release);
    }

    /// PERF-GT7-046: whether every job pushed so far has finished.
    bool QueueIdle();
    /// Returns once every job pushed so far has finished. A no-op on the recorder thread.
    /// PERF-050: the caller (the command thread) then owns the caches until its next Push or
    /// ReleaseExclusive; urgent work waits for it or is run by it (RunUrgentIfExclusive).
    void Drain();

    /// PERF-050: runs `work` as soon as the caches are free: on the recorder between two jobs
    /// (not behind the queued ones), or on the command thread while it owns them after a drain.
    /// Any thread; does not wait.
    void PushUrgent(Work&& work);

    /// Recorder thread, at a point where no job is half done: runs the queued urgent work.
    void RunUrgent();

    /// Command thread: runs the queued urgent work if it owns the caches after a drain.
    void RunUrgentIfExclusive();

    /// Command thread: gives up ownership of the caches taken by Drain (before it goes idle).
    void ReleaseExclusive();

    /// Command thread: whether it owns the caches after a drain.
    bool IsExclusive() {
        std::scoped_lock lk{mutex};
        return exclusive;
    }

    /// PERF-063: jobs pushed so far (command thread) and jobs finished (any thread).
    u64 PushedJobs() const noexcept {
        return pushed_jobs.load(std::memory_order_acquire);
    }
    u64 FinishedJobs() const noexcept {
        return finished_jobs.load(std::memory_order_acquire);
    }

    bool OnRecorderThread() const {
        const auto id = std::this_thread::get_id();
        return id == recorder_id.load(std::memory_order_acquire) ||
               id == second_recorder_id.load(std::memory_order_acquire);
    }
    /// FEAT-SGT-079: a second thread that records jobs for the recorder, in turn with it.
    void SetSecondRecorder(std::thread::id id) {
        second_recorder_id.store(id, std::memory_order_release);
    }

    std::thread::id RecorderThreadId() const {
        return recorder_id.load(std::memory_order_acquire);
    }

    /// FEAT-SGT-079 (SHADGT_RECORDER_B_QUEUE=1): the command thread queues the second owner's
    /// draws (work kind 2) into a queue of the second recorder thread's own; that thread takes
    /// them in its own loop (RunSecond). Still in turn: before a job (or a hand-over) each thread
    /// waits, outside every lock, until the other owner has ended its run before it and its
    /// mark covers the jobs before it. Each owner ends its own run: the first at a leave item the
    /// command thread queues before the second owner's first job of a run, the second at an end
    /// item queued before the next job of the first owner, or when it runs dry.
    struct SecondQueueHooks {
        std::function<void(u32 owner)> leave; ///< on the owner's thread: end its run, hand the turn over
        std::function<Work()> catch_up;       ///< command thread, before a first owner's job (may be empty)
        std::function<bool(bool before_work)> poll; ///< second thread: true while a held list is not due
    };
    /// Command thread, before the second thread runs RunSecond and before any job is queued.
    void EnableSecondQueue(SecondQueueHooks hooks);
    bool SecondQueue() const noexcept {
        return split;
    }
    /// The second recorder thread's loop; returns once the pipe stops.
    void RunSecond();
    struct SplitStats {
        std::array<u64, 2> taken{};       ///< jobs taken from each owner's queue
        std::array<u64, 2> waits{};       ///< times a thread waited for the other owner
        std::array<u64, 2> wait_us{};     ///< and for how long in all
        std::array<u64, 2> wait_max_us{}; ///< the longest
        std::array<u64, 2> mark_short{};  ///< the other owner's mark did not cover the jobs before (it left a list open)
        u64 leaves{};          ///< the first owner ended its run (leave items)
        u64 gc_ends{};         ///< end items the command thread queued for the second owner
        u64 self_ends{};       ///< runs the second owner ended when it ran dry
        u64 catch_ups{};       ///< register catch-ups queued for the first owner
        u64 idle_deferred{};   ///< the idle hook waited for the turn
        u64 urgent_deferred{}; ///< urgent work waited for the turn
    };
    SplitStats TakeSplitStats();
    /// FEAT-SGT-079 (SHADGT_RECORDER_B_DOWNSTREAM=1, test): urgent work and the idle hook run on
    /// the first owner at its place in job order (every other owner's mark covers its jobs before
    /// that place), not by the turn counters; the turn stays only as a counted fallback for a
    /// short mark. Set before any job is queued.
    void SetDownstream(bool on) noexcept {
        downstream = on;
    }
    bool Downstream() const noexcept {
        return downstream;
    }
    struct DownstreamCounts {
        u64 urgent_runs{}, idle_runs{};  ///< urgent batches and idle hooks run by the place test
        u64 ahead_of_turn{};             ///< the place test let one run where the turn would not
        u64 gave_up{};                   ///< a short mark: run by the turn, as before
        u64 windows{}, windows_differ{}; ///< early-fence windows released; the old count rule disagreed
    };
    static DownstreamCounts TakeDownstreamCounts() noexcept;
    static void NoteWindowRelease(bool differs) noexcept {
        ds_counts.windows.fetch_add(1, std::memory_order_relaxed);
        if (differs) ds_counts.windows_differ.fetch_add(1, std::memory_order_relaxed);
    }
    /// FEAT-SGT-079: an owner's jobs queued so far (exact on the thread that queues them).
    u64 OwnerJobsPushed(u32 owner) const noexcept {
        const u64 second = pushed_second.load(std::memory_order_acquire);
        return owner ? second : pushed_jobs.load(std::memory_order_acquire) - second;
    }

    struct Stats {
        u64 pushed;
        u64 drains;
        u64 drains_that_waited;
        u64 drain_wait_us;
        u64 push_waits;
        u64 recorder_busy_us;
        size_t max_queued;
        u64 stage_prepared; // PERF-067
        u64 stage_syncs;
        u64 stage_barriers;
        // DIAG-084: where the stage's time went (us).
        u64 stage_idle_us;     // waiting for jobs from the command thread
        u64 stage_prepare_us;  // preparing buffers
        u64 stage_lead_us;     // waiting because it was MaxLead jobs ahead
        u64 stage_sync_us;     // waiting for the recorder after a barrier or refused plan
    };
    /// The counters since the previous call (resets them).
    Stats TakeStats();

private:
    void Run(std::stop_token stop);
    // PERF-067
    void Forward(Work&& work);
    void RunStage(std::stop_token stop);
    void WaitFinished(u64 jobs);
    struct StageJob {
        Work run;
        Prepare prepare;
        JobKind kind;
        Work order; // R5: run by the dispatcher in job order before `prepare`
    };
    // R5: SHADGT_STAGE_WORKERS > 1: the stage thread dispatches jobs to worker threads that
    // prepare them in parallel, and forwards them to the recorder in order.
    struct InFlight {
        StageJob job;
        std::atomic<bool> done{};
        bool ok{true};
    };
    void RunDispatcher(std::stop_token stop);
    void RunWorker(std::stop_token stop, u32 index);
    void ForwardReady();
    void RedoWindow();
    u32 worker_count{1};
    std::deque<std::unique_ptr<InFlight>> window; // dispatcher only
    std::mutex work_mutex;
    std::condition_variable_any work_items_cv;
    std::deque<InFlight*> work_items;
    std::vector<std::jthread> workers;
    bool stage_enabled{};
    std::mutex stage_mutex;
    std::condition_variable_any stage_cv;
    std::deque<StageJob> stage_queue;
    u64 forwarded{}; // stage thread only
    std::atomic<u64> stage_syncs{};
    std::atomic<u64> stage_prepared{};
    std::atomic<u64> stage_barriers{};
    std::atomic<u64> stage_idle_us{};
    std::atomic<u64> stage_prepare_us{};
    std::atomic<u64> stage_lead_us{};
    std::atomic<u64> stage_sync_us{};
    static inline thread_local const char* push_tag = nullptr; // DIAG-069
    static inline thread_local u64 t_job_number = 0;           // FEAT-SGT-079
    std::function<void()> before_work;
    std::atomic<bool> before_work_on{false};
    static inline thread_local u32 t_job_where = 3;
    static inline thread_local bool t_job_item = false; // FEAT-SGT-079
    static inline thread_local u64 t_job_info = 0;
    static inline thread_local u32 push_work = 0;
    static inline thread_local bool push_pass_first = false; // FEAT-SGT-079
    static constexpr u64 JobInfoSize = 1 << 16;
    static inline std::unique_ptr<std::atomic<u64>[]> job_info;
    static inline std::unique_ptr<std::atomic<u64>[]> job_before;
    static inline std::unique_ptr<std::atomic<u64>[]> job_ahead; // FEAT-SGT-079
    static inline std::array<std::atomic<u64>, 2> jobs_done{};
    // FEAT-SGT-079 (SHADGT_RECORDER_B_MAP): the recorder thread's sample at its last run's start.
    static inline thread_local u64 t_ahead_run = ~u64{0};
    static inline thread_local std::array<u64, std::tuple_size_v<decltype(jobs_done)>> t_ahead_done{};
    // FEAT-SGT-079 (command thread): each owner's jobs queued so far, and at the last anchor.
    std::array<u64, std::tuple_size_v<decltype(jobs_done)>> push_owner_jobs{}, push_at_anchor{};
    u64 push_anchor_kind = 0;
    struct AheadCounts {
        std::atomic<u64> jobs{}, pass_first{}, dispatches{}, other_serial{}, after_anchor{};
        std::atomic<u64> could_jobs{}, could_runs{}, available{}, available_max{};
        std::array<std::atomic<u64>, 3> available_hist{}, anchor_kind{};
        std::atomic<u64> remaining_runs{}, remaining{}, remaining_max{}, remaining_none{};
        std::array<std::atomic<u64>, 3> remaining_hist{};
    };
    static AheadCounts ahead_counts; // defined in draw_pipe.cpp
    void NoteAhead(u64 number, u32 work, bool run_start) noexcept;
    static inline std::atomic<u64> jobs_kept{0};
    static inline std::atomic<u64> jobs_taken{0};
    static inline std::array<std::atomic<bool>, 2> owner_open{};
    static inline std::array<std::atomic<u64>, 2> owner_mark{};
    static inline std::atomic<u64> late_list_due{0}; // FEAT-SGT-079
    u64 push_second_jobs = 0; ///< command thread: second owner's jobs queued so far
    std::atomic<u64> pushed_second{0}; ///< FEAT-SGT-079: the same, for other threads
    u64 push_chunk = 0;       ///< command thread
    bool push_second = false; ///< command thread: the last job queued was the second owner's
    void NoteJobInfo(u64 number, u32 work) noexcept {
        if (!job_info) {
            return;
        }
        bool run_start = false;
        if (const bool second = work == 2; second != push_second) {
            push_second = second;
            ++push_chunk;
            run_start = true;
        }
        job_before[number & (JobInfoSize - 1)].store(push_second_jobs, std::memory_order_relaxed);
        push_second_jobs += work == 2;
        pushed_second.store(push_second_jobs, std::memory_order_release); // FEAT-SGT-079
        job_info[number & (JobInfoSize - 1)].store(work | (push_chunk << 8), std::memory_order_relaxed);
        if (AheadBooksOn()) NoteAhead(number, work, run_start); // FEAT-SGT-079
    }
    u64 jobs_run = 0; ///< recorder thread: jobs taken from the queue
    std::unordered_map<const char*, u64> barrier_tags;         // under stage_mutex
    std::chrono::steady_clock::time_point barrier_tags_since{};
    std::mutex stage_wait_mutex;
    std::condition_variable stage_wait_cv;
    std::atomic<u64> stage_wait_target{};
    std::jthread stage;

    std::mutex mutex;
    std::condition_variable_any work_cv;
    std::condition_variable_any done_cv;
    std::deque<Work> queue;
    // PERF-050
    std::deque<Work> urgent;
    std::atomic<bool> has_urgent{};
    std::atomic<bool> has_work{}; ///< PERF-GTS-382: jobs are queued (the recorder looks before sleeping)
    bool exclusive{};
    bool recorder_callback_running{}; // an urgent job or the idle hook is using the caches
    u64 pushed{};
    u64 finished{};
    // The command thread writes the one per job, the recorder the other: each its own cache line.
    alignas(64) std::atomic<u64> pushed_jobs{};
    alignas(64) std::atomic<u64> finished_jobs{};
    bool recorder_waiting{};
    const size_t max_pending;
    std::atomic<std::thread::id> recorder_id{};
    std::atomic<std::thread::id> second_recorder_id{}; // FEAT-SGT-079
    std::function<void()> thread_init;
    const std::function<void()> idle_hook; // D5
    Stats stats{};
    // FEAT-SGT-079 (SHADGT_RECORDER_B_QUEUE): the numbers the command thread queued each item
    // with, beside each queue; the flags mark items that are not jobs.
    static constexpr u64 LeaveItem = u64{1} << 63; ///< first owner's queue: end its run (the second's first job)
    static constexpr u64 EndItem = u64{1} << 62;   ///< second owner's queue: end its run (the next job, or 0)
    static constexpr u64 RegsItem = u64{1} << 61;  ///< first owner's queue: register catch-up
    static constexpr u64 NumberMask = RegsItem - 1;
    bool split{};
    SecondQueueHooks split_hooks;
    std::deque<u64> queue_numbers;   // under mutex
    std::deque<Work> queue_b;        // under mutex
    std::deque<u64> queue_b_numbers; // under mutex
    std::condition_variable_any second_cv;
    bool second_waiting{};  // under mutex
    bool second_stop{};     // under mutex
    bool b_open{};          // under mutex: the second owner's run is queued and not ended
    u64 b_ends_queued{};    // under mutex
    std::atomic<bool> has_work_b{};
    std::atomic<bool> second_running{};
    alignas(64) std::atomic<u64> a_left{};  ///< leave items the recorder has done
    alignas(64) std::atomic<u64> b_ended{}; ///< end items the second thread has done
    u64 a_left_local{};   // recorder thread
    u64 b_ended_local{};  // second thread
    bool idle_owed{};     // recorder thread: the idle hook waits for the turn
    // FEAT-SGT-079 (SHADGT_RECORDER_B_DOWNSTREAM=1): the first owner's place test.
    bool downstream{};
    const std::deque<u64>* a_batch_numbers{}; // recorder thread: the numbers of its batch
    struct DownstreamAtomics {
        std::atomic<u64> urgent_runs, idle_runs, ahead_of_turn, gave_up, windows, windows_differ; // static: zero
    };
    static inline DownstreamAtomics ds_counts;
    /// Under mutex, recorder thread: its place in job order (the job it is in, else the next
    /// item it takes; 0 when nothing is queued for it: after every job queued so far).
    u64 FirstPlaceLocked() const;
    /// Under mutex: whether urgent work or the idle hook may run on the first owner now.
    bool FirstMayRunLocked(bool count);
    /// Recorder thread: no run of the second owner is open after its own leave items.
    bool FirstHoldsTurn() const noexcept {
        return !split || b_ended.load(std::memory_order_acquire) >= a_left_local;
    }
    void WaitTurn(u32 me, u64 number);
    /// Under mutex: no run of the second owner is open or waiting to end.
    bool SecondEnded() const noexcept {
        return !split || (!b_open && b_ended.load(std::memory_order_acquire) >= b_ends_queued);
    }
    struct SplitCounts {
        std::array<std::atomic<u64>, 2> taken{}, waits{}, wait_us{}, wait_max_us{}, mark_short{};
        std::atomic<u64> leaves{}, gc_ends{}, self_ends{}, catch_ups{}, idle_deferred{}, urgent_deferred{};
    } split_counts;
    std::jthread recorder;
    std::mutex idle_mutex; // DIAG-114
    std::array<Idle, 512> idle_ring{};
    u32 idle_next{};
};

} // namespace AmdGpu
