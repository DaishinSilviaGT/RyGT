// REFACTOR-SGT-308: NativeRenderer's buffer and texture bindings, long-lived sets and late binding, moved from vk_rasterizer_native.cpp.
#include "video_core/renderer_vulkan/vk_rasterizer_native_internal.h"

namespace Vulkan {

namespace {


// WIDE-030: the same in a copy of a shader's flattened user data (constants the shader reads
// through user data pointers, copied when the draw was set up).
void WidenFlattened(u64 hash, u8* data, u32 size) {
    const float factor = WideFactor();
    if (factor == 1.0f || size < 64) return;
    static thread_local std::vector<float> m;
    m.resize(size / 4);
    std::memcpy(m.data(), data, m.size() * 4);
    FindCameraMatrices(m.data(), m.size(), [&](size_t o, bool rows, float l0, float l1, float l3) {
        for (int c = 0; c < 4; ++c) {
            const size_t i = rows ? o + c : o + c * 4;
            const float v = m[i] * factor;
            std::memcpy(data + i * 4, &v, 4);
        }
        LogWidened("flattened", hash, o * 4, rows, l0, l1, l3);
    });
}
} // namespace

// FEAT-SGT-079 (BUFMEMO): SHADGT_BUFFER_MEMO_ROUTE (see BindBuffers). 0 (unset) off, 1 on, 2 on and
// off in turns every 10 s (BufferRouteFrame, once a frame, sets the arm; a 10 s line in both).
int BufferRouteMode() {
    static const int mode = [] {
        const char* env = std::getenv("SHADGT_BUFFER_MEMO_ROUTE");
        return env && (env[0] == '1' || env[0] == '2') && env[1] == '\0' ? env[0] - '0' : 0;
    }();
    return mode;
}
std::atomic<bool> g_buffer_route_arm{true};
std::atomic<u64> g_buffer_route_checked{0}, g_buffer_route_differs{0};
void BufferRouteThread(); ///< (present) a recorder thread, for the arms' CPU cycles

static bool BufferRouteOn() {
    const int mode = BufferRouteMode();
    if (mode == 0) [[likely]] {
        return false;
    }
    static thread_local const bool registered = (BufferRouteThread(), true);
    (void)registered;
    return mode == 1 || g_buffer_route_arm.load(std::memory_order_relaxed);
}

/// One route hit in 64 (every one with SHADGT_RECORDER_B_VIEW_CHECK=1) runs the whole path.
static bool BufferRouteCheckDue() {
    static const bool every = [] {
        const char* env = std::getenv("SHADGT_RECORDER_B_VIEW_CHECK");
        return env && env[0] == '1';
    }();
    static thread_local u32 hits = 0;
    return every || (++hits & 63) == 0;
}

static void BufferRouteChecked(bool same) {
    g_buffer_route_checked.fetch_add(1, std::memory_order_relaxed);
    if (!same) g_buffer_route_differs.fetch_add(1, std::memory_order_relaxed);
}

// FEAT-SGT-079 (HITS, SHADGT_RECORDER_B_HITS=1): see HitsOn in the header. A thread's records and
// its counts (its own slot, read by the 10 s line; written by its thread only, no locked add).
namespace {
enum HitCount : u32 {
    HitTexRecorded,     ///< a quiet texture hit's last-use stamp recorded
    HitTexSame,         ///< a quiet texture hit whose picture was stamped this frame already
    HitSampledRecorded, ///< a sampled-frame stamp recorded (one-off tracking)
    HitMirrorRecorded,  ///< a fresh GuestBuffer hit's mirror stamp recorded
    HitMirrorSame,      ///< ... stamped this frame already
    HitApplies,         ///< applies that had records
    HitApplied,         ///< records applied
    HitApplyNs,         ///< their time
    HitNewer,           ///< a stamp found newer than the record when applied (must be 0)
    HitReaderPending,   ///< a stamp reader ran with this thread's records waiting (must be 0)
    HitSharedLayer,     ///< a quiet test that ran a large layered texture's change check
    HitSharedObserver,  ///< a quiet hit told the one-off observer (test)
    HitSharedLearning,  ///< a route hit told the direct-read learning (PERF-GTS-479)
    HitSharedSort,      ///< a fresh GuestBuffer hit that met CPU writes to sort (run as before)
    HitSharedMirrorAsk, ///< a view hit's first bind of a frame asked MirrorBuffer (run as before)
    // FEAT-SGT-079 (stamps1, HITS=2)
    StampRecUse,        ///< a last-use stamp recorded (a recorder in a job), hit or in-place site
    StampRecSampled,    ///< a sampled-frame stamp recorded
    StampRecMirror,     ///< a mirror used-frame stamp recorded
    StampSame,          ///< a stamp site whose stamp was stored or recorded already (nothing to send)
    StampSends,         ///< marker records sent down an own ring
    StampSent,          ///< records in them
    StampSentLater,     ///< ... sent in a later job than the first record's (they waited for a send point)
    StampNoRing,        ///< records stored in place: no own ring open at the send point (a recorder in a job)
    StampSendNs,        ///< the recorders' send time
    StampApplied,       ///< sequencer: records stored
    StampNewerSeq,      ///< sequencer: the stamp there was newer (kept)
    StampReleased,      ///< sequencer: a record for a released picture or mirror shell (KEEPS)
    StampApplyNs,       ///< sequencer: its time
    StampShadowBelow,   ///< sequencer: a record above its shadow (the shadow missed a stamp; must be 0)
    HitCounts
};
struct alignas(64) HitSlot {
    std::array<std::atomic<u64>, HitCounts> c{};
};
constexpr u32 HitSlots = 16;
std::array<HitSlot, HitSlots> g_hit_slots;
std::atomic<u32> g_hit_slot_count{0};
HitSlot g_hit_overflow; ///< threads past the 16th share one (counts only)
struct HitRecords {
    std::vector<std::pair<Native::ImageEntry*, u64>> textures; ///< frame | 1 << 63: sampled too
    std::vector<std::pair<void*, u64>> mirrors;                ///< Mirror*, frame
    u64 compute_lookups = 0, compute_bindings = 0;
    u32 depth = 0;
    HitSlot* slot = nullptr;
    u64 first_job = 0; ///< FEAT-SGT-079 (stamps1): the job of the oldest record waiting
};
thread_local HitRecords t_hits;
constexpr u64 HitSampledBit = u64{1} << 63;
/// FEAT-SGT-079 (stamps1): stores in place by reason, from any thread (not the per-thread slots:
/// every thread that stamps would claim one): no recorder, job item, recorder with no job.
std::array<std::atomic<u64>, 3> g_stamp_in_place{};
NativeRenderer* g_stamp_renderer = nullptr; ///< set when stamps1 goes in force
constexpr u64 HitNoUseBit = u64{1} << 62; ///< FEAT-SGT-079 (stamps1): a sampled-frame stamp only
constexpr u64 HitFrameMask = HitNoUseBit - 1;
/// FEAT-SGT-079 (stamps1): raises a shadow to at least v.
void StampRaise(std::atomic<u64>& a, u64 v) {
    u64 c = a.load(std::memory_order_relaxed);
    while (c < v && !a.compare_exchange_weak(c, v, std::memory_order_relaxed)) {
    }
}
void StampRaise(u64& plain, u64 v) {
    std::atomic_ref<u64> a{plain};
    u64 c = a.load(std::memory_order_relaxed);
    while (c < v && !a.compare_exchange_weak(c, v, std::memory_order_relaxed)) {
    }
}

HitSlot& OwnHitSlot() {
    HitRecords& h = t_hits;
    if (!h.slot) {
        const u32 at = g_hit_slot_count.fetch_add(1, std::memory_order_relaxed);
        h.slot = at < HitSlots ? &g_hit_slots[at] : &g_hit_overflow;
    }
    return *h.slot;
}
void HitAdd(HitCount which, u64 n = 1) {
    auto& c = OwnHitSlot().c[which];
    c.store(c.load(std::memory_order_relaxed) + n, std::memory_order_relaxed);
}
} // namespace

bool NativeRenderer::HitsOn() {
    static const bool on = [] {
        const char* env = std::getenv("SHADGT_RECORDER_B_HITS");
        return env && (env[0] == '1' || env[0] == '2'); // FEAT-SGT-079 (stamps1): 2 is 1 and more
    }();
    return on;
}

bool NativeRenderer::StampsWanted() {
    static const bool on = [] {
        const char* env = std::getenv("SHADGT_RECORDER_B_HITS");
        return env && env[0] == '2';
    }();
    return on;
}

// FEAT-SGT-079 (stamps1): a stamp of a recorder in a job becomes a record (the shadow raised
// at once, so a reader anywhere decides as before); elsewhere it is stored in place, counted.
bool NativeRenderer::StampRecord(Native::ImageEntry& entry, u64 at, u8 what) {
    const u32 out = !t_ctx ? 0 : AmdGpu::DrawPipe::JobItem() ? 1 : AmdGpu::DrawPipe::JobNumber() == 0 ? 2 : 3;
    if (out < 3) return g_stamp_in_place[out].fetch_add(1, std::memory_order_relaxed), false;
    const bool use = (what & 1) && std::max(entry.last_use.load(std::memory_order_relaxed),
                                            entry.last_use_sent.load(std::memory_order_relaxed)) < at;
    const bool sampled = (what & 2) && std::max(entry.sampled_frame.load(std::memory_order_relaxed),
                                                entry.sampled_sent.load(std::memory_order_relaxed)) < at;
    if (!use && !sampled) return HitAdd(StampSame), true;
    if (use) StampRaise(entry.last_use_sent, at), HitAdd(StampRecUse);
    if (sampled) StampRaise(entry.sampled_sent, at), HitAdd(StampRecSampled);
    HitRecords& h = t_hits;
    if (h.textures.empty() && h.mirrors.empty()) h.first_job = AmdGpu::DrawPipe::JobNumber();
    h.textures.emplace_back(&entry, at | (sampled ? HitSampledBit : 0) | (use ? 0 : HitNoUseBit));
    // Out of a hit run (an in-place site): sent now, so no record waits past its job.
    if (h.depth == 0) g_stamp_renderer->HitApply();
    return true;
}

bool NativeRenderer::StampRecordMirror(Mirror& mirror, u64 at) {
    const u32 out = !t_ctx ? 0 : AmdGpu::DrawPipe::JobItem() ? 1 : AmdGpu::DrawPipe::JobNumber() == 0 ? 2 : 3;
    if (out < 3) return g_stamp_in_place[out].fetch_add(1, std::memory_order_relaxed), false;
    if (std::max(std::atomic_ref<u64>(mirror.used_frame).load(std::memory_order_relaxed),
                 std::atomic_ref<u64>(mirror.used_sent).load(std::memory_order_relaxed)) >= at) {
        return HitAdd(StampSame), true;
    }
    StampRaise(mirror.used_sent, at);
    HitAdd(StampRecMirror);
    HitRecords& h = t_hits;
    if (h.textures.empty() && h.mirrors.empty()) h.first_job = AmdGpu::DrawPipe::JobNumber();
    h.mirrors.emplace_back(&mirror, at);
    if (h.depth == 0) g_stamp_renderer->HitApply(); // out of a hit run: sent now
    return true;
}

// The sequencer, replaying a recorder's list: its stamp records stored as a raise (an in-place
// store made since, outside a job, is never moved back; counted as newer).
void NativeRenderer::StampsApply(const std::vector<std::pair<Native::ImageEntry*, u64>>& textures,
                                 const std::vector<std::pair<void*, u64>>& mirrors) {
    const bool timed = Native::LockTime::Timed(); // FEAT-SGT-079 (free32): the ns for the HITS line only
    const u64 from = timed ? Native::LockTime::Ticks() : 0;
    u64 newer = 0, released = 0, below = 0;
    const auto store = [&](std::atomic<u64>& a, const std::atomic<u64>& sent, u64 at) {
        if (sent.load(std::memory_order_relaxed) < at) ++below;
        if (a.load(std::memory_order_relaxed) > at) ++newer;
        StampRaise(a, at);
    };
    for (const auto& [entry, stamp] : textures) {
        const u64 at = stamp & HitFrameMask;
        if (entry->keep_state.load(std::memory_order_relaxed) == 2) ++released;
        if (!(stamp & HitNoUseBit)) store(entry->last_use, entry->last_use_sent, at);
        if (stamp & HitSampledBit) store(entry->sampled_frame, entry->sampled_sent, at);
    }
    for (const auto& [pointer, at] : mirrors) {
        Mirror& mirror = *static_cast<Mirror*>(pointer);
        if (std::atomic_ref<u8>(mirror.keep_state).load(std::memory_order_relaxed) == 2) ++released;
        if (std::atomic_ref<u64>(mirror.used_sent).load(std::memory_order_relaxed) < at) ++below;
        if (std::atomic_ref<u64>(mirror.used_frame).load(std::memory_order_relaxed) > at) ++newer;
        StampRaise(mirror.used_frame, at);
    }
    HitAdd(StampApplied, textures.size() + mirrors.size());
    if (newer) HitAdd(StampNewerSeq, newer);
    if (released) HitAdd(StampReleased, released);
    if (below) HitAdd(StampShadowBelow, below);
    if (timed) HitAdd(StampApplyNs, Native::LockTime::Ticks() - from);
}

// A recorder in a job: its records as one marker on its own ring (no new channel: the ring the
// sequencer replays in job order). The vectors are taken.
bool NativeRenderer::StampsSend(std::vector<std::pair<Native::ImageEntry*, u64>>& textures,
                                std::vector<std::pair<void*, u64>>& mirrors) {
    Stream* const s = t_ctx ? &t_ctx->stream : nullptr;
    CommandRing* const ring = s && s->list ? s->cmd.Ring() : nullptr;
    if (!ring || (ring != a_ring.get() && ring != b_ring.get())) return false;
    const u64 before = ring->Recorded();
    ring->RecordMarker([t = std::move(textures), m = std::move(mirrors)](Scheduler&) { StampsApply(t, m); });
    // PERF-SGT-447: a marker is no command; a full barrier right before it is still the last.
    if (s->full_barrier_ring == ring && s->full_barrier_mark == before) {
        s->full_barrier_mark = ring->Recorded();
    }
    textures.clear();
    mirrors.clear();
    return true;
}

bool NativeRenderer::HitRunOpen() {
    return HitsOn() && t_hits.depth != 0;
}

NativeRenderer::HitRun::HitRun(NativeRenderer& renderer) : n{renderer} {
    if (HitsOn()) {
        ++t_hits.depth;
        open = true;
    }
}

NativeRenderer::HitRun::~HitRun() {
    if (open && --t_hits.depth == 0) n.HitApply();
}

void NativeRenderer::HitStampTexture(Native::ImageEntry& entry, bool sampled) {
    if (KeepsOn()) KeepTouch(entry); // FEAT-SGT-079 (KEEPS): a hit on a kept or released picture
    if (Native::g_stamp_record.load(std::memory_order_relaxed)) { // FEAT-SGT-079 (stamps1)
        const u8 what = u8(1 | (sampled ? 2 : 0));
        if (!StampRecord(entry, frame, what)) { // stored in place (counted there)
            entry.last_use.store(frame, std::memory_order_relaxed);
            if (what & 2) entry.sampled_frame.store(frame, std::memory_order_relaxed);
        }
        return;
    }
    const bool use = entry.last_use.load(std::memory_order_relaxed) != frame;
    sampled = sampled && entry.sampled_frame.load(std::memory_order_relaxed) != frame;
    if (use || sampled) {
        t_hits.textures.emplace_back(&entry, frame | (sampled ? HitSampledBit : 0));
        HitAdd(HitTexRecorded);
        if (sampled) HitAdd(HitSampledRecorded);
    } else {
        HitAdd(HitTexSame); // the store would write what is there
    }
}

void NativeRenderer::HitStampMirror(Mirror& mirror) {
    if (KeepsOn()) KeepTouchMirror(mirror); // FEAT-SGT-079 (KEEPS)
    if (Native::g_stamp_record.load(std::memory_order_relaxed)) { // FEAT-SGT-079 (stamps1)
        MirrorStamp(mirror);
        return;
    }
    if (mirror.used_frame != frame) {
        t_hits.mirrors.emplace_back(&mirror, frame);
        HitAdd(HitMirrorRecorded);
    } else {
        HitAdd(HitMirrorSame);
    }
}

void NativeRenderer::HitCountCompute(u32 bindings) {
    ++t_hits.compute_lookups;
    t_hits.compute_bindings += bindings;
}

// The records' stores, in the order made, each what the hit stored before (its frame). Nothing
// between a record and here was other than a hit (every other path applies first), so no picture
// or mirror can have gone and nothing read the stamps; a stamp already newer is counted (must be 0)
// and kept, as a later store would have left it.
void NativeRenderer::HitApply() {
    if (!HitsOn()) [[likely]] {
        return;
    }
    HitRecords& h = t_hits;
    if (h.compute_lookups != 0) {
        stats.compute_texture_lookups += h.compute_lookups;
        stats.compute_texture_bindings += h.compute_bindings;
        h.compute_lookups = h.compute_bindings = 0;
    }
    if (h.textures.empty() && h.mirrors.empty()) {
        return;
    }
    // FEAT-SGT-079 (free32): the clocks feed the HITS line's ns only, read with LOCKTIME=1.
    const bool timed = Native::LockTime::Timed();
    const auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (Native::g_stamp_record.load(std::memory_order_relaxed)) { // FEAT-SGT-079 (stamps1)
        const u64 n = h.textures.size() + h.mirrors.size();
        if (AmdGpu::DrawPipe::JobNumber() != h.first_job) HitAdd(StampSentLater, n);
        const u64 from = timed ? Native::LockTime::Ticks() : 0;
        if (StampsSend(h.textures, h.mirrors)) {
            HitAdd(StampSends);
            HitAdd(StampSent, n);
            if (timed) HitAdd(StampSendNs, Native::LockTime::Ticks() - from);
            return;
        }
        HitAdd(StampNoRing, n); // stored in place below, as HITS=1
    }
    u64 newer = 0;
    for (const auto& [entry, stamp] : h.textures) {
        const u64 at = stamp & HitFrameMask;
        if (KeepsOn()) KeepTouch(*entry); // FEAT-SGT-079 (KEEPS)
        if (stamp & HitNoUseBit) {
        } else if (entry->last_use.load(std::memory_order_relaxed) > at) {
            ++newer;
        } else {
            entry->last_use.store(at, std::memory_order_relaxed);
        }
        if (stamp & HitSampledBit) {
            if (entry->sampled_frame.load(std::memory_order_relaxed) > at) {
                ++newer;
            } else {
                entry->sampled_frame.store(at, std::memory_order_relaxed);
            }
        }
    }
    for (const auto& [pointer, at] : h.mirrors) {
        Mirror& mirror = *static_cast<Mirror*>(pointer);
        if (KeepsOn()) KeepTouchMirror(mirror); // FEAT-SGT-079 (KEEPS)
        // FEAT-SGT-079 (free7): a relaxed atomic (a draw without `mutex` may apply here too).
        std::atomic_ref<u64> used{mirror.used_frame};
        if (used.load(std::memory_order_relaxed) > at) {
            ++newer;
        } else {
            used.store(at, std::memory_order_relaxed);
        }
    }
    const u64 applied = h.textures.size() + h.mirrors.size();
    Native::LockTime::NoteOrdered(Native::LockTime::OrdStamp); // FEAT-SGT-079 (ordered1)
    h.textures.clear();
    h.mirrors.clear();
    HitAdd(HitApplies);
    HitAdd(HitApplied, applied);
    if (newer) HitAdd(HitNewer, newer);
    if (timed) {
        HitAdd(HitApplyNs, u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - start).count()));
    }
}

void NativeRenderer::HitShared(u32 kind) {
    HitAdd(HitCount(HitSharedLayer + std::min<u32>(kind, 4)));
}

void NativeRenderer::HitReaderCheck() {
    if (!HitsOn()) [[likely]] {
        return;
    }
    if (!t_hits.textures.empty() || !t_hits.mirrors.empty()) HitAdd(HitReaderPending);
}

// Every 10 s (the thread that counts the frame): per frame, the records and the hits that needed
// none, the applies and their cost, and the checks (must be 0).
void NativeRenderer::ReportHits() {
    // FEAT-SGT-079 (stamps1): in force once an own ring exists (looked at here, each frame, until then).
    static bool stamps_noted = false;
    if (!stamps_noted && StampsWanted()) {
        if (!KeepsOn()) {
            stamps_noted = true;
            LOG_WARNING(Render_Vulkan, "FEAT-SGT-079 stamps1: not in force (SHADGT_RECORDER_B_HITS=2 needs "
                                       "SHADGT_RECORDER_B_KEEPS=1: a record names a picture until the "
                                       "sequencer meets it); HITS=1 behaviour");
        } else if (a_ring || b_ring) {
            stamps_noted = true;
            g_stamp_renderer = this;
            Native::g_stamp_record.store(&NativeRenderer::StampRecord, std::memory_order_release);
            LOG_INFO(Render_Vulkan, "FEAT-SGT-079 stamps1: in force from frame {}: a recorder's stamps in a "
                                    "job go to the sequencer down its own ring", frame);
        }
    }
    static std::array<u64, HitCounts> seen{};
    static std::chrono::steady_clock::time_point since{};
    static u64 frames = 0;
    ++frames;
    const auto now = std::chrono::steady_clock::now();
    if (since == std::chrono::steady_clock::time_point{}) {
        since = now;
        frames = 0;
        return;
    }
    if (now - since < std::chrono::seconds{10}) {
        return;
    }
    std::array<u64, HitCounts> sum{};
    const u32 slots = std::min(g_hit_slot_count.load(std::memory_order_relaxed), HitSlots);
    for (u32 i = 0; i < slots; ++i) {
        for (u32 k = 0; k < HitCounts; ++k) sum[k] += g_hit_slots[i].c[k].load(std::memory_order_relaxed);
    }
    for (u32 k = 0; k < HitCounts; ++k) sum[k] += g_hit_overflow.c[k].load(std::memory_order_relaxed);
    std::array<u64, HitCounts> d{};
    for (u32 k = 0; k < HitCounts; ++k) d[k] = sum[k] - seen[k];
    seen = sum;
    const double per = frames ? double(frames) : 1.0;
    const double secs = std::chrono::duration<double>(now - since).count();
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 (HITS) in {:.1f} s, {} frames (a frame): quiet texture hits recorded {:.1f}, "
                "already stamped this frame {:.1f}, sampled frames recorded {:.1f}; fresh GuestBuffer "
                "mirror hits recorded {:.1f}, already stamped {:.1f}; applies {:.1f} with {:.1f} records; "
                "recorders' apply time {:.1f} us a 10 s (sequencer 0: nothing goes there yet); hits that "
                "still wrote shared state: layer change checks {:.1f}, test observer {:.1f}, learning notes "
                "{:.1f}, CPU writes to sort {:.1f}, mirror asks {:.1f}; checks: stamps newer than the "
                "record {} (must be 0; a guard), stamp readers and droppers with records waiting {} "
                "(must be 0)",
                secs, frames, double(d[HitTexRecorded]) / per, double(d[HitTexSame]) / per,
                double(d[HitSampledRecorded]) / per, double(d[HitMirrorRecorded]) / per,
                double(d[HitMirrorSame]) / per, double(d[HitApplies]) / per,
                double(d[HitApplied]) / per, double(d[HitApplyNs]) / 1e3 * (10.0 / secs),
                double(d[HitSharedLayer]) / per, double(d[HitSharedObserver]) / per,
                double(d[HitSharedLearning]) / per, double(d[HitSharedSort]) / per,
                double(d[HitSharedMirrorAsk]) / per, d[HitNewer],
                d[HitReaderPending]);
    if (Native::g_stamp_record.load(std::memory_order_relaxed)) { // FEAT-SGT-079 (stamps1)
        // TSC ticks to us over the period (the steady clock's rate).
        static u64 tick_from = 0;
        static auto clock_from = now;
        const u64 tick_now = Native::LockTime::Ticks();
        const double period_us = std::chrono::duration<double, std::micro>(now - clock_from).count();
        const double tick_us = tick_from && tick_now > tick_from && period_us > 0
                                   ? double(tick_now - tick_from) / period_us : 0.0;
        tick_from = tick_now, clock_from = now;
        const auto us = [&](u64 ticks) { return tick_us > 0 ? double(ticks) / tick_us * (10.0 / secs) : 0.0; };
        std::string readers;
        static constexpr std::array<const char*, Native::StampReaders> names{
            "find existing", "evict", "superseded", "listed", "oldest kept shadow", "young", "kept scan",
            "keep frames", "recycle", "one-off", "display", "small", "mirror idle", "mirror sweep"};
        static std::array<std::array<u64, 3>, Native::StampReaders> reads_seen{};
        for (u32 r = 0; r < Native::StampReaders; ++r) {
            std::array<u64, 3> v{};
            for (u32 k = 0; k < 3; ++k) {
                const u64 now_k = Native::g_stamp_reads[r][k].load(std::memory_order_relaxed);
                v[k] = now_k - reads_seen[r][k];
                reads_seen[r][k] = now_k;
            }
            if (v[0]) readers += fmt::format("{}{} {}/{}/{}", readers.empty() ? "" : ", ", names[r], v[0], v[1], v[2]);
        }
        static std::array<u64, 3> in_place_seen{};
        std::array<u64, 3> in_place{};
        for (u32 k = 0; k < 3; ++k) {
            const u64 v = g_stamp_in_place[k].load(std::memory_order_relaxed);
            in_place[k] = v - in_place_seen[k];
            in_place_seen[k] = v;
        }
        static std::array<u64, 4> evict_seen{};
        std::array<u64, 4> evict{};
        for (u32 k = 0; k < 4; ++k) {
            const u64 v = Native::g_stamp_evict_where[k].load(std::memory_order_relaxed);
            evict[k] = v - evict_seen[k];
            evict_seen[k] = v;
        }
        constexpr double RecordBytes = 16.0; // a record: a pointer and a frame
        LOG_WARNING(Render_Vulkan,
                    "FEAT-SGT-079 stamps1 in {:.1f} s (a frame): recorded last use {:.1f}, sampled {:.1f}, "
                    "mirror {:.1f}; already stored or recorded {:.1f}; stored in place: no recorder {:.1f}, "
                    "job item {:.1f}, recorder with no job {:.1f}, no own ring at the send {:.1f} | sent "
                    "{:.1f} markers with {:.1f} records ({:.0f} ring bytes a frame), {:.1f} sent in a later job (must be 0); "
                    "sequencer stored {:.1f} (must equal sent over time), kept a newer stamp {:.1f}, released shells {} "
                    "(must be 0), a record above its shadow {} (must be 0) | cost: recorders' "
                    "sends {:.1f} us, sequencer {:.1f} us a 10 s | readers (looked / a record not yet stored / "
                    "decision differs from the stored stamp alone; decided with the larger): {} | EvictImages ran on: no "
                    "recorder {}, a job item {}, a recorder with no job {}, a recorder in a job {}",
                    secs, double(d[StampRecUse]) / per, double(d[StampRecSampled]) / per,
                    double(d[StampRecMirror]) / per, double(d[StampSame]) / per, double(in_place[0]) / per,
                    double(in_place[1]) / per, double(in_place[2]) / per, double(d[StampNoRing]) / per,
                    double(d[StampSends]) / per, double(d[StampSent]) / per,
                    (double(d[StampSent]) * RecordBytes + double(d[StampSends]) * 64.0) / per,
                    double(d[StampSentLater]) / per, double(d[StampApplied]) / per,
                    double(d[StampNewerSeq]) / per, d[StampReleased], d[StampShadowBelow], us(d[StampSendNs]), us(d[StampApplyNs]),
                    readers.empty() ? std::string{"none"} : readers, evict[0], evict[1], evict[2], evict[3]);
    }
    since = now;
    frames = 0;
}


// DIAG-GTS-509: a shader binding as a texture an image a checkerboard draw wrote.
static void NoteCheckerboardRead(VAddr address, u64 program, bool storage) {
    if (!CheckerboardDiagOn()) {
        return;
    }
    {
        std::scoped_lock lock{CheckerboardDiag::mutex};
        if (!CheckerboardDiag::targets.contains(address) || CheckerboardDiag::readers.size() >= 128 ||
            std::ranges::find(CheckerboardDiag::readers, std::pair{address, program}) !=
                CheckerboardDiag::readers.end()) {
            return;
        }
        CheckerboardDiag::readers.emplace_back(address, program);
    }
    LOG_WARNING(Render_Vulkan, "DIAG-GTS-510: shader {:#x} binds as a texture the image {:#x} a "
                               "2-sample-depth draw wrote{}",
                program, address, storage ? " as storage" : "");
}
void NativeRenderer::BindBuffers(const Shader::Info& stage, const AmdGpu::Regs& regs, bool compute,
                                 Shader::Backend::Bindings& binding, DrawBindings& b) {
    HitRun hit_run{*this}; // FEAT-SGT-079 (HITS): GuestBuffer's fresh hits' stamps, applied at its end
    const u64 alignment = r.instance.StorageMinAlignment();
#if !defined(NDEBUG)
    if (r.FrameDumpCollecting() && !compute &&
        regs.depth_buffer.DepthAddress() == 0x100ca70000 &&
        stage.sw_stage == Shader::SwStage::Vertex) {
        std::string values;
        for (size_t i = 0; i < std::min<size_t>(stage.flattened_ud_buf.size(), 64); ++i) {
            values += fmt::format(" {}:{:08x}@{:x}", i, stage.flattened_ud_buf[i],
                i < stage.flattened_ud_src.size() ? stage.flattened_ud_src[i] : 0);
        }
        r.FrameDumpEvent(fmt::format("shadow constants vs {:#x}:{}", stage.pgm_hash, values));
    }
    // DIAG-150 (SHADGT_WATCH_SHADERS=<hex,...>): a watched shader's buffers, how they are bound
    // and the first bytes guest memory holds there, and its flattened user data.
    if (Rasterizer::ExposureLogOn()) {
        r.ExposureLogShader(stage, "native"); // FIX-153 (diagnosis)
    }
    static const bool watching = Common::DiagEnv("SHADGT_WATCH_SHADERS") != nullptr;
    const bool watched = watching && IsWatchedShader(stage.pgm_hash);
    static std::atomic<u64> watched_binds{};
    const u64 watched_bind = watched ? ++watched_binds : 0;
    // SHADGT_WATCH_SHADERS_ALL=1: every bind of the watched shaders, not a sample.
    static const bool log_all = Common::DiagEnv("SHADGT_WATCH_SHADERS_ALL") != nullptr;
    const bool log_watched =
        watched && (log_all || watched_bind <= 8 || watched_bind % 300 == 0);
    if (log_watched) {
        std::string flat;
        for (size_t i = 0; i < std::min<size_t>(stage.flattened_ud_buf.size(), 192); ++i) {
            flat += fmt::format(" {:08x}", stage.flattened_ud_buf[i]);
        }
        LOG_WARNING(Render_Vulkan, "DIAG-150: native shader {:#x} use {}: {} dwords flattened:{}",
                    stage.pgm_hash, watched_bind, stage.flattened_ud_buf.size(), flat);
        // FIX-153 (diagnosis): where the walker read each run of flattened dwords.
        std::string sources;
        const auto& src = stage.flattened_ud_src;
        for (size_t i = 0; i < src.size();) {
            size_t j = i + 1;
            while (j < src.size() && src[j] != 0 && src[j] == src[j - 1] + 4) {
                ++j;
            }
            if (src[i] != 0) {
                sources += fmt::format(" [{}..{}] {:#x}", i, j - 1, src[i]);
            }
            i = j;
        }
        LOG_WARNING(Render_Vulkan, "DIAG-150: native shader {:#x} use {} sources:{}",
                    stage.pgm_hash, watched_bind, sources);
    }
#else
    constexpr bool watched = false;
    constexpr bool log_watched = false;
#endif
    // AMD defaults to the validated descriptor-backed buffer path
    // rather than repeating guest page-table walks for each scalar constant load.
    static const bool composition_descriptors = [&] {
        const char* env = std::getenv("SHADGT_COMPOSITION_BUFFER_DESCRIPTORS");
        return env && *env ? env[0] == '1' : r.instance.GetVendorID() == 0x1002;
    }();
    const bool descriptor_composition = composition_descriptors &&
        stage.sw_stage == Shader::SwStage::Fragment && IsSceneCompositionShader(stage.pgm_hash);
    static const bool postprocess_descriptors = [&] {
        const char* env = std::getenv("SHADGT_POSTPROCESS_BUFFER_DESCRIPTORS");
        return env && *env ? env[0] == '1' : r.instance.GetVendorID() == 0x1002;
    }();
    const bool descriptor_postprocess = postprocess_descriptors &&
        stage.sw_stage == Shader::SwStage::Fragment &&
        (stage.pgm_hash == 0x184b619c || stage.pgm_hash == 0x7cd92fb8);
#if !defined(NDEBUG)
    // Diagnostic A/B: retain shader compilation but use descriptor bindings.
    static const bool descriptor_only_a82d2fe = [] {
        const char* value = std::getenv("SHADGT_A82D2FE_DESCRIPTOR_ONLY");
        return value && value[0] == '1';
    }();
    const bool force_descriptor = descriptor_only_a82d2fe &&
        stage.sw_stage == Shader::SwStage::Compute && stage.pgm_hash == 0xa82d2fe;
    static std::atomic<bool> descriptor_diagnostic_logged{};
    if (force_descriptor && !descriptor_diagnostic_logged.exchange(true))
        LOG_WARNING(Render_Vulkan, "DIAG: 0xa82d2fe descriptor-only buffer binding active");
#else
    constexpr bool force_descriptor = false;
#endif
    // OPT-015: the stage set's upload memos (flattened user data, clip planes, D3 table).
    const u32 upload_slot = Shader::Backend::StageSet(u32(stage.sw_stage)) * 3;
    auto* direct = stage.uses_direct && !descriptor_composition && !force_descriptor
        ? r.buffer_cache.GetDirectMemory() : nullptr;
    // D3's table: page table L1 and zero page, then base, size and valid of each buffer read
    // through it.
    static thread_local DirectTableScratch table_scratch;
    auto direct_entries = table_scratch.Begin(stage.buffers.size(), direct != nullptr);
    constexpr u64 GpuAddressLimit = 1ULL << 40;
    u32 index = 0;
    for (const auto& desc : stage.buffers) {
        const u32 buffer_index = index++;
        ChurnScope churn_use{desc.is_written ? ChurnShaderWrite : ChurnShaderRead}; // FEAT-SGT-079 (CHURN)
        vk::DescriptorBufferInfo info{VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
        u64 bind_base = 0, bind_size = 0; // FEAT-SGT-079 (free18): for a null one's note
        if (desc.IsSpecial()) {
            HitApply(); // FEAT-SGT-079 (HITS): uploads may begin a list
            switch (desc.buffer_type) {
            case Shader::BufferType::GdsBuffer:
                info = {Handle<VkBuffer_T>(gds->NativeHandle()), 0, gds->Size()};
                break;
            case Shader::BufferType::Flatbuf: {
                const u32 size = static_cast<u32>(stage.flattened_ud_buf.size() * sizeof(u32));
                if (size != 0) {
                    const auto [buffer, offset, data] = Allocate(size, alignment);
                    std::memcpy(data, stage.flattened_ud_buf.data(), size);
                    if (Ctx().widen_flat && stage.sw_stage == Shader::SwStage::Vertex) {
                        WidenFlattened(stage.pgm_hash, reinterpret_cast<u8*>(data), size); // WIDE-030
                    }
                    info = {buffer, offset, size};
                }
                if (watched) {
                    CompareFlatSources(stage); // DIAG-211 (diagnosis)
                }
                NoteStaleFlats(stage); // DIAG-237 (diagnosis)
                break;
            }
            case Shader::BufferType::ClipPlanes:
                if (regs.clipper_control.user_clip_plane_enable != 0) {
                    std::array<float, AmdGpu::NUM_CLIP_PLANES * 4> planes{};
                    for (u32 i = 0; i < AmdGpu::NUM_CLIP_PLANES; ++i) {
                        const auto& plane = regs.clip_user_data[i];
                        planes[i * 4 + 0] = std::bit_cast<float>(plane.data_x);
                        planes[i * 4 + 1] = std::bit_cast<float>(plane.data_y);
                        planes[i * 4 + 2] = std::bit_cast<float>(plane.data_z);
                        planes[i * 4 + 3] = std::bit_cast<float>(plane.data_w);
                    }
                    const auto [buffer, offset] = UploadBytes(upload_slot + 1, planes.data(),
                                                              sizeof(planes), alignment); // OPT-015
                    info = {buffer, offset, sizeof(planes)};
                }
                break;
            case Shader::BufferType::DirectTable: {
                auto* memory = r.buffer_cache.GetDirectMemory();
                const auto table = table_scratch.Pack(stage.buffers.size(), direct_entries, memory);
                if (memory) {
                    Shader::DirectLearning::NoteBind(stage.pgm_hash, table.subspan(1), [&](u32 slot) {
                        return stage.buffers[slot].IsDirectEligible();
                    });
                }
                const u32 bytes = static_cast<u32>(table.size_bytes());
                const auto [buffer, offset] = UploadBytes(upload_slot + 2, table.data(), bytes, alignment);
                info = {buffer, offset, bytes};
                break;
            }
            case Shader::BufferType::SharedMemory: {
                const auto& cs_program = r.liverpool->DrawCsRegs();
                const u64 lds_size =
                    std::max<u64>(u64(cs_program.SharedMemSize()) * cs_program.NumWorkgroups(), 16);
                // GCN LDS is undefined when a workgroup starts: one GPU-only buffer serves every
                // dispatch (they are separated by barriers).
                if (!lds || lds->Size() < lds_size) {
                    lds = device->CreateBuffer({
                        .size = std::max<u64>(Common::AlignUp(lds_size, 1_MB), 4_MB),
                        .usage = Native::Rhi::BufferUsageStorage,
                        .memory = Native::Rhi::MemoryKind::DeviceLocal,
                        .name = "native lds",
                    });
                }
                if (lds) {
                    info = {Handle<VkBuffer_T>(lds->NativeHandle()), 0, lds_size};
                }
                break;
            }
            default: {
                static std::atomic<u32> logged{};
                if (Sample(logged)) {
                    LOG_WARNING(Render_Vulkan,
                                "NAT-101: shader {:#x} uses buffer type {}, not supported in "
                                "native mode; bound empty",
                                stage.pgm_hash, u32(desc.buffer_type));
                }
                break;
            }
            }
        } else {
            const auto vsharp = desc.GetSharp(stage);
            Native::LockTime::LookupClock lookup_time{Native::LockTime::BufNotEligible}; // FEAT-SGT-079 (LOCKTIME)
            const u64 base = vsharp.base_address;
            const u64 sharp_size = vsharp.GetSize();
            bind_base = base, bind_size = sharp_size; // FEAT-SGT-079 (free18)
            // PERF-SGT-457 (SHADGT_BUFFER_BIND_MEMO=0: off, =check: the full path still runs and
            // its answer is compared): a buffer read in place resolves to the same imported view
            // and offset while nothing it was resolved from has changed, so the answer is
            // remembered by address, size and the descriptor properties the path below tests.
            // What it was resolved from: the regions, mirrors and mappings (buffer_generation
            // and unmap_generation), the imported views (their epoch) and the end of the game's
            // per-frame memory; the listed ranges behind the cuts are fixed at start. In GT7's
            // cockpit view 90% of 19,500 such binds a frame repeat an earlier one, each at about
            // a quarter of the full path's cost. The table is small on purpose: at 1 MB its own
            // lines pushed the recorder's data out of the cache and took back most of the gain.
            struct alignas(64) BufferBindMemo {
                u64 base = 0, key = 0, epoch = 0, cut = 0;
                vk::DescriptorBufferInfo info{};
                u32 adjust = 0;
                u32 frame_try = 0; // frame's low 31 bits; top bit: the full path tried a mirror
            };
            constexpr u32 MemoSets = 256; // two ways each, 32 KB
            static const int memo_mode = [] {
                const char* env = std::getenv("SHADGT_BUFFER_BIND_MEMO");
#if !defined(NDEBUG)
                // A hit skips this path's debug probes and watches: off unless asked for.
                if (!env || !*env) return 0;
#endif
                return !env || !*env ? 1 : env[0] == '0' ? 0 : env[0] == 'c' ? 2 : 1;
            }();
            static thread_local std::unique_ptr<BufferBindMemo[]> bind_memos;
            BufferBindMemo* memo_set = nullptr;
            BufferBindMemo* memo_found = nullptr; // the entry holding this key
            bool memo_hit = false, memo_bound = false;
            bool memo_in_view = false, memo_mirror_try = false;
            u32 memo_adjust = 0;
            const u64 memo_key = (sharp_size << 8) | 0x80 |
                                 (vsharp.num_records == UINT32_MAX ? 1 : 0) |
                                 (desc.IsDirectCandidate() ? 2 : 0) | (desc.NoDirect() ? 4 : 0) |
                                 (desc.IsDirectEligible() ? 8 : 0) |
                                 (descriptor_postprocess ? 16 : 0) | (direct ? 32 : 0);
            // Each of the three only ever counts up, so their sum moves when any does.
            // FEAT-SGT-079 (free14): mixed, not summed: a generation read as of a job may be
            // lower than one read before (a later job's bump left out), and a sum then met an
            // older one after the view epoch moved (a view unmapped) by as much.
            const u64 memo_epoch = (u64(buffer_generation) + UnmarkedReleases()) * 0x9E3779B97F4A7C15ull ^ // free47
                                   unmap_generation.load(std::memory_order_acquire) * 0xC2B2AE3D27D4EB4Full ^
                                   VideoCore::DirectMemory::ImportedViewEpoch();
            const u64 memo_cut = PerFrameEnd();
            const u32 memo_frame = static_cast<u32>(frame) & 0x7fffffffu;
            // FEAT-SGT-079 (BUFMEMO; SHADGT_BUFFER_MEMO_ROUTE=1 on, 2 = on and off in turns every
            // 10 s; off by default): the memo above remembers only binds that ended in an imported
            // view. A read that goes on to GuestBuffer (a mirror, a region, a copy) was never
            // remembered (and its entry was cleared), so it took the whole path below every time:
            // the readable cut, the per-frame and listed cuts, the region, mirror and direct-read
            // tests, and only then GuestBuffer, which has its own memo (OPT-003) and its own checks.
            // In GT7's paused Tokyo replay about 12,500 lookups a frame found no entry, nearly all of
            // them bound through GuestBuffer (5.15 ms of the two recorders' time, GuestBuffer's
            // included). This table remembers what that path decided (the size after the cuts,
            // whether a mirror is asked for, whether the buffer is copied, whether the direct-read
            // learning was told) under the epoch and cut of the memo above, and a hit asks GuestBuffer
            // with exactly those arguments: what is bound, and every check of the region, mirror or
            // copy behind it, stays GuestBuffer's. The two inputs the epoch does not cover are looked
            // at again at each hit: whether GPU work wrote the range lately (the small-buffer copy)
            // and the menus' snapshot limit. A thread's own table (no recorder reads another's).
            // Off: not looked at, nothing stored. One hit in 64 (every one with
            // SHADGT_RECORDER_B_VIEW_CHECK=1) runs the whole path instead and compares its decisions.
            struct alignas(32) BufferRouteMemo {
                u64 base = 0, key = 0, epoch = 0;
                u32 size = 0;  // as GuestBuffer was asked (after the cuts)
                u32 flags = 0; // RouteValid, RouteMirror, ...
            };
            enum : u32 {
                RouteValid = 1, RouteMirror = 2, RouteCopy = 4, RouteNote = 8, RouteMenus = 16,
                RouteNewer = 32, // the way stored last of its set
            };
            constexpr u32 RouteSets = 2048; // two ways each, 128 KB
            const bool route_on = memo_mode == 1 && BufferRouteOn();
            static thread_local std::unique_ptr<BufferRouteMemo[]> route_memos;
            static thread_local u64 route_cut = 0;
            BufferRouteMemo* route_set = nullptr;
            BufferRouteMemo* route_found = nullptr;
            BufferRouteMemo route_check{}; // a hit run the whole way, to compare
            bool route_checking = false;
            // What the whole path decided, when it asked GuestBuffer.
            bool route_called = false, route_bound = false, route_mirror = false, route_copy = false,
                 route_note = false;
            u64 route_size = 0;
            u8 bound_how = 0; // FEAT-SGT-079 (LOCKTIME): 1 page table, 2 imported view, 3 GuestBuffer
            u64 memo_mixed = 0;
            if (memo_mode != 0 && !desc.is_written && stage.pgm_hash != 0x8aa6e00c &&
                !BindSplitDiagOn() && !watched && !log_watched && GridVramMode() == 0 &&
                !Common::DiagnosticsBuilt && !Native::OrderedTiming::Enabled() &&
                base != 0 && sharp_size != 0 && sharp_size < GpuAddressLimit) {
                lookup_time.Set(Native::LockTime::BufNoEntry);
                if (!bind_memos) {
                    bind_memos = std::make_unique<BufferBindMemo[]>(MemoSets * 2);
                }
                const u64 mixed = (base ^ (memo_key << 20)) * 0x9E3779B97F4A7C15ull;
                memo_mixed = mixed;
                memo_set = &bind_memos[(mixed >> 56) * 2];
                if (memo_set[0].base == base && memo_set[0].key == memo_key) {
                    memo_found = &memo_set[0];
                } else if (memo_set[1].base == base && memo_set[1].key == memo_key) {
                    memo_found = &memo_set[1];
                }
                // PERF-SGT-462: not what may be copied when recorded (its size as bound, after
                // the cuts: the V#'s own is often far larger). A copy is never remembered.
                memo_hit = memo_found && memo_found->epoch == memo_epoch &&
                           memo_found->cut == memo_cut &&
                           memo_found->info.range - memo_found->adjust > SmallBufferCopyBytes();
                // FEAT-SGT-079 (free14): the safety net: an answer naming a buffer in the dead set
                // is forgotten; the whole path answers (counted: must be 0).
                if (memo_hit && Native::DeadHandles::IsDead(u64(VkBuffer(memo_found->info.buffer)),
                                                            Native::DeadHandles::DeadBuffer)) [[unlikely]] {
                    dead_refused[RefuseBindMemo].fetch_add(1, std::memory_order_relaxed);
                    memo_found->epoch = ~memo_epoch;
                    memo_hit = false;
                }
                if (memo_hit && memo_mode == 1) {
                    const u64 size = memo_found->info.range - memo_found->adjust;
                    if ((memo_found->frame_try & 0x7fffffffu) != memo_frame) {
                        // Its first bind of a frame: the full path asks once a frame whether
                        // the range deserves a mirror (a mirror made moves the epoch on).
                        if (memo_found->frame_try & 0x80000000u) {
                            if (HitRunOpen()) HitShared(4); // FEAT-SGT-079 (HITS): counted
                            HitApply(); // FEAT-SGT-079 (HITS): not a hit's work
                            std::ignore = MirrorBuffer(base, size);
                        }
                        memo_found->frame_try = (memo_found->frame_try & 0x80000000u) | memo_frame;
                    }
                    info = memo_found->info;
                    b.push.AddOffset(binding.buffer, memo_found->adjust);
                    Ctx().last_bound = Bound::InPlace;
                    g_bind_hash = stage.pgm_hash; // DIAG-SGT-003
                    if (vsharp.GetStride() == 144) {
                        b.diag_records = base; // DIAG-214 (diagnosis)
                    }
                    if (InPlaceSampled()) {
                        in_place.Note(BoundKind(3), base, size); // NAT-142
                    }
                    memo_bound = true;
                }
                if (memo_found) lookup_time.Set(memo_bound ? Native::LockTime::BufMemoHit : Native::LockTime::BufStale);
                if (Native::LockTime::Timed()) { // FEAT-SGT-079 (LOCKTIME): what moved, and why entries go stale
                    namespace L = Native::LockTime;
                    static thread_local std::array<u64, 4> moved_seen{};
                    const std::array<u64, 4> now{u64(buffer_generation) + UnmarkedReleases(), // free47
                                                 unmap_generation.load(std::memory_order_relaxed),
                                                 VideoCore::DirectMemory::ImportedViewEpoch(), memo_cut};
                    for (u32 k = 0; k < 4; ++k) {
                        if (now[k] != moved_seen[k]) L::NoteLookup(L::Lookup(L::MovedBufferGeneration + k));
                    }
                    moved_seen = now;
                    if (memo_found && !memo_bound && memo_found->epoch == memo_epoch &&
                        memo_found->cut == memo_cut) {
                        L::NoteLookup(L::ViewStaleSmall); // stored at or under the copy limit
                    }
                }
                if (route_on && !memo_bound) { // FEAT-SGT-079 (BUFMEMO)
                    if (!route_memos) {
                        route_memos = std::make_unique<BufferRouteMemo[]>(RouteSets * 2);
                        route_cut = memo_cut;
                    }
                    if (route_cut != memo_cut) { // the per-frame memory's end moved: all go
                        std::fill_n(route_memos.get(), RouteSets * 2, BufferRouteMemo{});
                        route_cut = memo_cut;
                    }
                    route_set = &route_memos[((mixed >> 53) & (RouteSets - 1)) * 2];
                    for (u32 way = 0; way < 2; ++way) {
                        if ((route_set[way].flags & RouteValid) && route_set[way].base == base &&
                            route_set[way].key == memo_key) {
                            route_found = &route_set[way];
                        }
                    }
                    if (route_found) {
                        const BufferRouteMemo e = *route_found;
                        const u64 below = SnapshotBelow();
                        if (e.epoch != memo_epoch) {
                            lookup_time.Set(Native::LockTime::BufStale);
                            Native::LockTime::NoteLookup(Native::LockTime::RouteStaleEpoch);
                        } else if (((e.flags & RouteMenus) != 0) != (below != 0) ||
                                   ((e.flags & RouteCopy) != 0) !=
                                       (e.size > below && e.size <= SmallBufferCopyBytes() &&
                                        !GpuWroteLately(frame, base, e.size))) {
                            lookup_time.Set(Native::LockTime::BufStale);
                            Native::LockTime::NoteLookup(Native::LockTime::RouteStaleCopy);
                        } else if (BufferRouteCheckDue()) {
                            lookup_time.Set(Native::LockTime::RouteChecked);
                            route_checking = true;
                            route_check = e;
                        } else {
                            g_bind_hash = stage.pgm_hash; // DIAG-SGT-003
                            if (vsharp.GetStride() == 144) {
                                b.diag_records = base; // DIAG-214 (diagnosis)
                            }
                            if (e.flags & RouteNote) {
                                if (HitRunOpen()) HitShared(2); // FEAT-SGT-079 (HITS): the learning's books
                                Shader::DirectLearning::NoteWouldReadInPlace(stage.pgm_hash, buffer_index);
                            }
                            std::optional<std::pair<vk::Buffer, u64>> found;
                            {
                                Native::LockTime::LookupClock guest_time{Native::LockTime::BufGuestCall};
                                found = GuestBuffer(base, e.size, false, (e.flags & RouteMirror) != 0,
                                                    (e.flags & RouteCopy) != 0);
                            }
                            if (found) {
                                const u64 aligned = Common::AlignDown(found->second, alignment);
                                const u64 adjust = found->second - aligned;
                                b.push.AddOffset(binding.buffer, static_cast<u32>(adjust));
                                info = {found->first, aligned, e.size + adjust};
                                Native::LockTime::NoteLookup(Native::LockTime::BufGuest);
                                if (InPlaceSampled()) {
                                    in_place.Note(BoundKind(3), base, e.size); // NAT-142
                                }
                            } else if (RegionOver(base, e.size)) {
                                b.failed = true; // as the whole path below
                            }
                            lookup_time.Set(Native::LockTime::BufRouteHit);
                            memo_bound = true;
                        }
                    }
                }
            }
            if (memo_bound && memo_mixed != 0 && Native::LockTime::Timed()) {
                Native::LockTime::NoteSeen(memo_mixed | 1, frame, false); // FEAT-SGT-079 (LOCKTIME)
            }
            if (!memo_bound) {
            HitApply(); // FEAT-SGT-079 (HITS): the whole path is not a hit
#if !defined(NDEBUG)
            // DIAG-204 (SHADGT_PROBE_SHADER=<hash>): that program's buffers and their first bytes.
            static const u64 probe_hash = [] {
                const char* env = std::getenv("SHADGT_PROBE_SHADER");
                return env && *env ? std::strtoull(env, nullptr, 16) : 0;
            }();
            if (probe_hash != 0 && stage.pgm_hash == probe_hash) {
                static std::atomic<u32> probes{};
                if (const u32 n = probes++; n < 64) {
                    std::array<u32, 16> head{};
                    const bool read = base != 0 && Core::RytyMemory::GuardedCopy(
                        head.data(), reinterpret_cast<const void*>(base), sizeof(head));
                    LOG_WARNING(Render_Vulkan,
                                "DIAG-204: {:#x} buffer {} V# base {:#x} stride {} records {} "
                                "dfmt {} nfmt {} swizzle {} tid {}: {}",
                                stage.pgm_hash, buffer_index, base, vsharp.GetStride(),
                                vsharp.num_records, u32(vsharp.GetDataFmt()),
                                u32(vsharp.GetNumberFmt()), u32(vsharp.swizzle_enable),
                                u32(vsharp.add_tid_enable),
                                read ? fmt::format("{:08x}", fmt::join(head, " "))
                                     : std::string{"unreadable"});
                }
            }
#endif
            // FIX-031 / FIX-036 / FIX-046: V#s that are not buffers are bound empty.
            const bool impossible =
                vsharp.num_records != UINT32_MAX &&
                (sharp_size >= GpuAddressLimit || base + sharp_size > GpuAddressLimit ||
                 (sharp_size >= 1_GB && base != 0 && !r.memory->IsValidMapping(base)));
            const bool unmapped =
                !impossible && base != 0 && sharp_size != 0 && !r.IsMappedStart(base);
            const bool bindable = base != 0 && sharp_size != 0 && !impossible && !unmapped;
            u64 size = bindable ? r.memory->ClampRangeSize(base, sharp_size) : 0;
            static const bool readable_cut = [] {
                const char* env = std::getenv("SHADGT_NATIVE_READABLE_CUT");
                return !(env && env[0] == '0');
            }();
            auto* readable_direct = r.buffer_cache.GetDirectMemory();
            g_bind_hash = stage.pgm_hash; // DIAG-SGT-003
            if (bindable) size = Native::ReadableBindingSize(base, size, desc.is_written,
                readable_cut, readable_direct != nullptr,
                [&](u64 a, u64 n) { std::shared_lock lock{buffer_map_mutex}; return RegionOver(a, n) != nullptr; },
                [&](u64 a, u64 n) { return readable_direct->EnsureImported(a, n); },
                [&](u64 a, u64 n) { return Native::ReadablePrefix(reinterpret_cast<const void*>(a), n); });
            if (bindable) size = PerFrameReadCut(base, size, desc.is_written); // FIX-GT7-195
            if (bindable) size = PerFrameWriteCut(base, size, desc.is_written); // FIX-SGT-191
            if (bindable) size = ListedReadCut(base, size, desc.is_written); // FIX-GT7-196
            // PERF-SGT-284: GT7's occlusion block from video memory.
            std::optional<std::pair<vk::Buffer, u64>> grid;
            if (bindable && size != 0) grid = GridScratch(&stage, base, size);
            if (grid) {
                info = {grid->first, grid->second, size};
                b.writes_buffers |= desc.is_written;
                if (desc.is_written) {
                    SnapshotLease::MarkUnsafe(base, size, 16);
                    b.gpu_writes.emplace_back(base, size); // NAT-119
                }
            }
            if (bindable && size != 0 && !grid) {
#if !defined(NDEBUG)
                // FIX-174 (diagnosis, SHADGT_NATIVE_WATCH_BUFFER=<hex address>+<hex size>): the
                // shaders that bind a buffer over that range (the first ones, then now and then).
                static const std::pair<VAddr, VAddr> watch_buffer = [] {
                    const char* env = Common::DiagEnv("SHADGT_NATIVE_WATCH_BUFFER");
                    if (!env || !*env) {
                        return std::pair<VAddr, VAddr>{};
                    }
                    char* end = nullptr;
                    const VAddr at = std::strtoull(env, &end, 16);
                    const u64 length = end && *end == '+' ? std::strtoull(end + 1, nullptr, 16) : 1;
                    return std::pair<VAddr, VAddr>{at, at + std::max<u64>(length, 1)};
                }();
                if (watch_buffer.first != 0 && base < watch_buffer.second &&
                    base + size > watch_buffer.first) {
                    static std::atomic<u32> watch_logged{};
                    if (Sample(watch_logged)) {
                        LOG_WARNING(Render_Vulkan,
                                    "FIX-174 watch: {} shader {:#x} binds buffer {} {:#x}+{:#x} "
                                    "(frame {})",
                                    stage.sw_stage == Shader::SwStage::Compute ? "compute" : "draw",
                                    stage.pgm_hash, desc.is_written ? "write" : "read", base,
                                    size, frame);
                    }
                }
#endif
                if (vsharp.GetStride() == 144 && !desc.is_written) {
                    b.diag_records = base; // DIAG-214 (diagnosis)
                }
#if !defined(NDEBUG)
                const auto log_buffer = [&](const char* how) {
                    if (!log_watched) {
                        return;
                    }
                    std::array<u32, 4> head{};
                    const bool read = Core::RytyMemory::GuardedCopy(head.data(),
                                                        reinterpret_cast<const void*>(base),
                                                        std::min<u64>(size, sizeof(head)));
                    LOG_WARNING(Render_Vulkan,
                                "DIAG-150: frame {} native shader {:#x} use {} buffer {} {} "
                                "{:#x}+{:#x} stride {} records {:#x}: {}; memory {}",
                                frame, stage.pgm_hash, watched_bind, buffer_index,
                                desc.is_written ? "write" : "read", base, size, vsharp.GetStride(),
                                vsharp.num_records, how,
                                read ? fmt::format("{:08x} {:08x} {:08x} {:08x}", head[0], head[1],
                                                   head[2], head[3])
                                     : std::string{"unreadable"});
                };
#else
                constexpr auto log_buffer = [](const char*) {};
#endif
                // This known shader's 12-byte arguments are CPU command parameters. Freeze
                // them once for both the shader fallback and transfer path; GPU-backed
                // arguments retain the normal shader path and are never read as CPU values.
                const bool freeze_fill_args = stage.pgm_hash == 0x8aa6e00c &&
                    !desc.is_written && size >= 12 &&
                    (size == 12 || size == 16 ||
                     desc.post_op == Shader::SharpFetchPostOp::ReadConstPointer) &&
                    !RegionOver(base, 12);
                // 1848e4ed: keep bounded, read-only storage in a reusable device-local
                // mirror. The first direct view avoids a cross-piece gather while warming it.
                static const u64 mirror_storage = [] {
                    const char* env = std::getenv("SHADGT_NATIVE_MIRROR_STORAGE");
                    if (!env || !*env) return u64{64} * 1_MB;
                    char* end = nullptr;
                    const auto mb = std::strtoull(env, &end, 10);
                    if (*env == '-' || end == env || *end || mb > 4096) return u64{64} * 1_MB;
                    return u64{mb} * 1_MB;
                }();
                // PERF-SGT-462: a small read-only buffer no GPU work touched lately is copied
                // when recorded, as below the menus' limit: no mirror, no read in place.
                const u64 menu_below = SnapshotBelow();
                const bool copy_small = !desc.is_written && size > menu_below &&
                    size <= SmallBufferCopyBytes() && !GpuWroteLately(frame, base, size);
                const u64 snapshot_below = copy_small ? size : menu_below;
                const bool mirrored_read = !freeze_fill_args && !desc.is_written &&
                    size <= mirror_storage && size > snapshot_below &&
                    vsharp.num_records != UINT32_MAX;
                bool mirror_bound = mirrored_read;
                std::optional<std::pair<vk::Buffer, u64>> in_view;
#if !defined(NDEBUG)
                const auto note_path = [&](u32 slot) { // DIAG-GTS-456
                    std::scoped_lock lock{g_barrier_stats_mutex};
                    auto& c = g_stage_buffer_paths[std::min<u32>(u32(stage.sw_stage), 7)];
                    ++c[slot];
                    c[slot + 1] += size;
                };
#endif
                if (mirrored_read && !RegionOver(base, size) && !MirrorHolding(base, size)) {
#if !defined(NDEBUG)
                    note_path(4); // first use: mirror made, this bind reads a direct view
#endif
                    std::ignore = MirrorBuffer(base, size);
                    memo_mirror_try = true;
                    mirror_bound = false;
                    if (direct && direct->EnsureImported(base, size)) {
                        if (const auto view = direct->FindBuffer(base, size)) {
                            in_view = std::pair{view->first->Handle(), view->second};
                            Ctx().last_bound = Bound::InPlace;
                            if (BindSplitDiagOn()) { // DIAG-SGT-003
                                NoteBindSplit(base, size, BindInPlaceRead, frame, stage.pgm_hash);
                            }
                        }
                    }
                }
#if !defined(NDEBUG)
                if (mirror_bound) note_path(2); // DIAG-GTS-456: bound from the mirror
#endif
                // PERF-SGT-257: a slot translated without the direct path (PERF-GTS-479's learned
                // flag, or SHADGT_FRAGMENT_IN_PLACE) is read in place through its storage descriptor
                // where the page table would have read it: the imported view holding the range,
                // else one span alias over it (FIX-SGT-014). Without this it fell to GuestBuffer,
                // which copies a range no single view holds (FIX-SGT-202's 59 -> 18 fps).
                if (!freeze_fill_args && !mirror_bound && !in_view && readable_direct &&
                    desc.IsDirectCandidate() && desc.NoDirect() &&
                    !(descriptor_postprocess && !desc.is_written) && size < (u64{1} << 32) &&
                    size > snapshot_below && !RegionOver(base, size) &&
                    readable_direct->EnsureImported(base, size)) {
                    auto view = readable_direct->FindBuffer(base, size);
#ifdef SHADGT_DIAGNOSTICS
                    const bool single = view.has_value();
#endif
                    // Without span aliases two thirds of GT Sport's such reads were copied
                    // (about 4 fps in a race).
                    if (!view) {
                        view = readable_direct->FindOrImportSpan(base, size);
                    }
                    if (view) {
                        in_view = std::pair{view->first->Handle(), view->second};
                        Ctx().last_bound = Bound::InPlace;
                    }
#ifdef SHADGT_DIAGNOSTICS
                    NoteNoDirectBind(stage.sw_stage, single ? 0 : view ? 1 : 2, size);
#endif
                }
                // PERF-GTS-479: a slot learned off that would read in place here is learned back.
                // Not gated on RegionOver: the region over such a buffer is the one its copy made
                // (and it kept the other shaders' direct reads off the range too).
                if (desc.IsDirectCandidate() && desc.NoDirect() && !freeze_fill_args &&
                    !mirror_bound && !in_view && direct &&
                    !(descriptor_postprocess && !desc.is_written) && size < (u64{1} << 32) &&
                    (desc.is_written || size > snapshot_below)) {
                    Shader::DirectLearning::NoteWouldReadInPlace(stage.pgm_hash, buffer_index);
                    route_note = true; // FEAT-SGT-079 (BUFMEMO): a route hit tells it too
                }
                // FEAT-SGT-079 (BUFMEMO): what GuestBuffer is asked, for the route memo.
                const auto guest_buffer = [&] {
                    route_called = true;
                    route_size = size;
                    route_mirror = mirror_bound;
                    route_copy = copy_small;
                    Native::LockTime::LookupClock guest_time{Native::LockTime::BufGuestCall}; // (LOCKTIME)
                    return GuestBuffer(base, size, desc.is_written, mirror_bound, copy_small);
                };
                if (!freeze_fill_args && !mirror_bound && !in_view && direct &&
                    !(descriptor_postprocess && !desc.is_written) &&
                    desc.IsDirectEligible() && size < (u64{1} << 32) &&
                    (desc.is_written || size > snapshot_below) && // FIX-170
                    !RegionOver(base, size) && direct->EnsureImported(base, size)) {
                    // D3: read in place through the page table; nothing bound.
                    direct_entries[buffer_index] = {u32(base), u32(base >> 32), u32(size), 1u};
                    Native::LockTime::NoteLookup(Native::LockTime::BufDirect); // FEAT-SGT-079 (LOCKTIME)
                    bound_how = 1;
                    if (desc.is_written) {
                        NoteGpuWrite(frame, base, size); // PERF-SGT-247
                        DropGathers(base, size);         // FIX-SGT-282
                    }
                    if (BindSplitDiagOn()) { // DIAG-SGT-003
                        NoteBindSplit(base, size, desc.is_written ? BindDirectWrite : BindDirectRead,
                                      frame, stage.pgm_hash);
                    }
                    // PERF-SGT-247: GT7 (races too) when nothing wrote the prefix lately.
                    const bool prefix_snapshot = SnapshotBelow() >= 4_KB ||
                        (ComputePrefixSnapshotOn() && !desc.is_written &&
                         stage.hw_stage == Shader::HwStage::Compute && size >= 4_KB &&
                         desc.post_op == Shader::SharpFetchPostOp::ReadConstPointer &&
                         !GpuWroteLately(frame, base, 4_KB));
                    if (prefix_snapshot && stage.hw_stage == Shader::HwStage::Compute &&
                        size >= 4_KB &&
                        desc.post_op == Shader::SharpFetchPostOp::ReadConstPointer) {
                        constexpr u64 PrefixSize = 4_KB;
                        const auto [source, offset] = SnapshotRange(base, PrefixSize).value();
                        // PERF-GTS-461: the dispatch reads the snapshot where it lies in the
                        // list's upload memory (storage-aligned, kept until the list retires),
                        // instead of a device-local copy made for it. Each copy came with a
                        // transfer->compute barrier and ended rendering: ~170 GPU drains a frame
                        // in GT Sport's garage. SHADGT_COMPUTE_PREFIX_COPY=1: copy, as before.
                        static const bool prefix_copy = [] {
                            const char* env = std::getenv("SHADGT_COMPUTE_PREFIX_COPY");
                            return env && env[0] == '1';
                        }();
                        if (!prefix_copy) {
                            info = {source, offset, PrefixSize};
                            direct_entries[buffer_index][3] = u32(PrefixSize);
                        }
                        auto prefix = !prefix_copy ? nullptr : device->CreateBuffer({
                            .size = PrefixSize,
                            .usage = Native::Rhi::BufferUsageStorage |
                                     Native::Rhi::BufferUsageTransferDst,
                            .memory = Native::Rhi::MemoryKind::DeviceLocal,
                            .name = "native scalar prefix"});
                        if (prefix) {
                            EndRendering();
                            const vk::Buffer target{Handle<VkBuffer_T>(prefix->NativeHandle())};
                            // PERF-GTS-453: no resource_recording_serial bump. The copy writes a
                            // buffer made for this dispatch, and the transfer->compute barrier
                            // below orders it; the bump only made RunNeedsBarrier add a full
                            // barrier before every such dispatch (GT Sport's cube-map filter
                            // 0xd0af5a54, ~144 dispatches a frame in the garage, never overlapped).
                            Ctx().stream.cmd.copyBuffer(source, target,
                                vk::BufferCopy{.srcOffset = offset, .dstOffset = 0,
                                               .size = PrefixSize});
                            Ctx().stream.list->Barrier(Native::Rhi::ScopeTransfer,
                                                 Native::Rhi::ScopeCompute);
                            info = {target, 0, PrefixSize};
                            direct_entries[buffer_index][3] = u32(PrefixSize);
                            Ctx().stream.keep.push_back(std::move(prefix));
                        }
                    }
                    // Bounded zero-copy scalar prefix: alias an existing imported view.
                    // No gather, snapshot or new buffer allocation; out-of-prefix reads
                    // retain the existing direct translation and its full bounds.
                    static const bool prefix_descriptor = [&] {
                        const char* env = std::getenv("SHADGT_COMPUTE_PREFIX_DESCRIPTOR");
                        return env && *env ? env[0] == '1' : r.instance.GetVendorID() == 0x1002;
                    }();
                    if (prefix_descriptor && stage.sw_stage == Shader::SwStage::Compute &&
                        stage.pgm_hash == 0xd0af5a54 && !desc.is_written && size >= 4_KB &&
                        direct_entries[buffer_index][3] == 1u &&
                        desc.post_op == Shader::SharpFetchPostOp::ReadConstPointer) {
                        constexpr u64 PrefixSize = 4_KB;
                        if (const auto found = direct->FindBuffer(base, PrefixSize)) {
                            const u64 aligned = Common::AlignDown(found->second, alignment);
                            const u64 adjust = found->second - aligned;
                            b.push.AddOffset(binding.buffer, static_cast<u32>(adjust));
                            info = {found->first->Handle(), aligned, PrefixSize + adjust};
                            direct_entries[buffer_index][3] = u32(PrefixSize);
                        }
                    }
                    if (InPlaceSampled()) {
                        in_place.Note(2, base, size); // NAT-142
                    }
#if !defined(NDEBUG)
                    {
                        // DIAG-GTS-456: read in place over the page table, by stage.
                        std::scoped_lock lock{g_barrier_stats_mutex};
                        auto& c = g_stage_buffer_paths[std::min<u32>(u32(stage.sw_stage), 7)];
                        ++c[0];
                        c[1] += size;
                        if (desc.is_written) ++c[6];
                        if (mirrored_read) ++c[7];
                    }
#endif
                    log_buffer("in place through the page table (D3)");
                } else if (const auto found = freeze_fill_args
                                                  ? SnapshotRange(base, 12)
                                                  : (in_view ? in_view : guest_buffer())) {
                    log_buffer(Ctx().last_bound == Bound::Region   ? "region"
                               : Ctx().last_bound == Bound::Mirror ? "mirror"
                                                             : "in place");
                    // A transfer fill may only use the exact CPU-owned argument snapshot
                    // already bound to this dispatch, never a later read of guest memory.
                    if (stage.pgm_hash == 0x8aa6e00c && !desc.is_written && size >= 12) {
                        for (const auto& chunk : Ctx().stream.chunks) {
                            if (chunk.buffer->Mapped() &&
                                vk::Buffer{Handle<VkBuffer_T>(chunk.buffer->NativeHandle())} ==
                                    found->first && found->second <= chunk.buffer->Size() &&
                                12 <= chunk.buffer->Size() - found->second) {
                                std::array<u32, 3> words{};
                                std::memcpy(words.data(), chunk.buffer->Mapped() + found->second,
                                            sizeof(words));
                                b.fill_arguments_snapshot = words;
                                break;
                            }
                        }
                    }
                    if (watched && Ctx().last_bound == Bound::Region && !desc.is_written) {
                        CompareRegion(base, size, vsharp.GetStride(), found->first, found->second,
                                      stage.pgm_hash); // DIAG-211 (diagnosis)
                    }
                    const u64 aligned = Common::AlignDown(found->second, alignment);
                    const u64 adjust = found->second - aligned;
                    b.push.AddOffset(binding.buffer, static_cast<u32>(adjust));
                    const u64 bound_size = freeze_fill_args ? 12 : size;
                    memo_in_view = in_view.has_value();
                    Native::LockTime::NoteLookup(memo_in_view ? Native::LockTime::BufView : Native::LockTime::BufGuest); // FEAT-SGT-079 (LOCKTIME)
                    bound_how = memo_in_view ? 2 : 3;
                    route_bound = route_called && !memo_in_view && !freeze_fill_args; // FEAT-SGT-079 (BUFMEMO)
                    memo_adjust = static_cast<u32>(adjust);
                    info = {found->first, aligned, bound_size + adjust};
                    b.writes_buffers |= desc.is_written;
                    if (InPlaceSampled()) {
                        in_place.Note(BoundKind(desc.is_written ? 4 : 3), base, size); // NAT-142
                    }
                    if (desc.is_written) {
                        SnapshotLease::MarkUnsafe(base, size, 16);
                        b.gpu_writes.emplace_back(base, size); // NAT-119
                    }
                } else if (RegionOver(base, size)) {
                    // A failed overlapping merge cannot fall back to a null descriptor:
                    // the work must not read stale guest bytes or silently drop its writes.
                    b.failed = true;
                }
            }
            if (memo_set) {
                if (memo_hit && !(memo_in_view && memo_found->info.buffer == info.buffer &&
                                  memo_found->info.offset == info.offset &&
                                  memo_found->info.range == info.range &&
                                  memo_found->adjust == memo_adjust)) {
                    static std::atomic<u32> logged{};
                    if (Sample(logged)) {
                        LOG_ERROR(Render_Vulkan,
                                  "PERF-SGT-457 check: shader {:#x} buffer {:#x}+{:#x} key {:#x} "
                                  "in view {} offset {:#x} range {:#x} adjust {}, remembered "
                                  "{:#x} {:#x} {} (frame {})",
                                  stage.pgm_hash, base, sharp_size, memo_key & 0xff, memo_in_view,
                                  u64(info.offset), u64(info.range), memo_adjust,
                                  u64(memo_found->info.offset), u64(memo_found->info.range),
                                  memo_found->adjust, frame);
                    }
                }
                if (memo_in_view) {
                    BufferBindMemo* into = memo_found;
                    if (!into) {
                        // An empty way, else the one not used for longer, else either.
                        const u32 f0 = memo_set[0].frame_try & 0x7fffffffu;
                        const u32 f1 = memo_set[1].frame_try & 0x7fffffffu;
                        into = &memo_set[memo_set[0].base == 0 ? 0 : memo_set[1].base == 0 ? 1
                                         : f0 != f1 ? (f0 < f1 ? 0 : 1) : (base >> 6) & 1];
                        if (into->base != 0 && into->epoch == memo_epoch && into->cut == memo_cut) {
                            Native::LockTime::NoteLookup(Native::LockTime::ViewEvictLive); // FEAT-SGT-079 (LOCKTIME)
                        }
                    }
                    *into = {base, memo_key, memo_epoch, memo_cut, info, memo_adjust,
                             memo_frame | (memo_mirror_try ? 0x80000000u : 0u)};
                } else if (memo_found) {
                    *memo_found = {}; // bound another way now
                }
                // FEAT-SGT-079 (BUFMEMO): the route remembered (a hit run the whole way compared
                // first). Not when the whole path asked for a mirror itself (it does that once a frame
                // at most, through its candidates) or bound otherwise than through GuestBuffer.
                const bool route_keep = route_bound && !memo_mirror_try && route_size < (u64{1} << 32);
                if (route_checking) {
                    const u32 want = (route_mirror ? RouteMirror : 0u) | (route_copy ? RouteCopy : 0u) |
                                     (route_note ? RouteNote : 0u);
                    const u32 had = route_check.flags & (RouteMirror | RouteCopy | RouteNote);
                    const bool same = route_keep && route_size == route_check.size && want == had;
                    BufferRouteChecked(same);
                    if (!same) {
                        static std::atomic<u32> logged{};
                        if (Sample(logged)) {
                            LOG_ERROR(Render_Vulkan,
                                      "FEAT-SGT-079 (BUFMEMO) check: shader {:#x} buffer {:#x}+{:#x} key "
                                      "{:#x}: the whole path {} size {:#x} flags {:#x} (mirror asked {}, "
                                      "bound how {}), remembered size {:#x} flags {:#x} (frame {})",
                                      stage.pgm_hash, base, sharp_size, memo_key & 0xff,
                                      route_called ? "asked GuestBuffer" : "did not ask GuestBuffer",
                                      route_size, want, memo_mirror_try, bound_how, route_check.size,
                                      had, frame);
                        }
                    }
                }
                if (route_set && route_keep) {
                    const u64 below = SnapshotBelow();
                    BufferRouteMemo* into = route_found;
                    if (!into) {
                        // An empty or out-of-date way, else the one stored before the other.
                        const auto free = [&](const BufferRouteMemo& m) {
                            return !(m.flags & RouteValid) || m.epoch != memo_epoch;
                        };
                        into = &route_set[free(route_set[0]) ? 0 : free(route_set[1]) ? 1
                                          : (route_set[0].flags & RouteNewer) ? 1 : 0];
                        if (!free(*into)) {
                            Native::LockTime::NoteLookup(Native::LockTime::RouteEvictLive); // (LOCKTIME)
                        }
                    }
                    for (u32 way = 0; way < 2; ++way) route_set[way].flags &= ~u32{RouteNewer};
                    *into = {base, memo_key, memo_epoch, static_cast<u32>(route_size),
                             RouteValid | RouteNewer | (route_mirror ? RouteMirror : 0u) |
                                 (route_copy ? RouteCopy : 0u) | (route_note ? RouteNote : 0u) |
                                 (below != 0 ? RouteMenus : 0u)};
                    Native::LockTime::NoteLookup(Native::LockTime::RouteStored); // (LOCKTIME)
                } else if (route_set) {
                    if (route_bound) {
                        Native::LockTime::NoteLookup(Native::LockTime::RouteNoStore); // (LOCKTIME)
                    }
                    if (route_found) *route_found = {}; // bound another way now
                }
                // FEAT-SGT-079 (LOCKTIME): the lookups that found no entry, by how they were bound
                // and whether the same one was looked up before; every eligible one is noted (hits
                // above).
                if (Native::LockTime::Timed()) {
                    namespace L = Native::LockTime;
                    const bool no_entry = !memo_found && !route_found;
                    const L::Lookup seen = L::NoteSeen(memo_mixed | 1, frame, no_entry);
                    if (no_entry) {
                        L::NoteLookup(seen);
                        L::NoteLookup(bound_how == 1   ? L::NoEntryDirect
                                      : bound_how == 2 ? L::NoEntryView
                                      : bound_how != 3 ? L::NoEntryNone
                                      : route_copy     ? L::NoEntryCopy
                                      : route_mirror   ? L::NoEntryMirror
                                                       : L::NoEntryGuest);
                        if (ListedInPlace(base, 1)) L::NoteLookup(L::NoEntryPerFrame);
                    }
                }
            }
            } // PERF-SGT-457
        }
        if(SceneTrace::Id())r.FrameDumpEvent(fmt::format("scene-buffer id={} stage={} program={:#x} binding={} descriptor={} special={} written={} handle={:#x} offset={} range={} direct={}",SceneTrace::Id(),u32(stage.sw_stage),stage.pgm_hash,binding.unified,buffer_index,desc.IsSpecial(),desc.is_written,reinterpret_cast<u64>(static_cast<VkBuffer>(info.buffer)),info.offset,info.range,stage.uses_direct));
        if (!info.buffer && !desc.IsSpecial() && BookKept()) [[unlikely]] { // FEAT-SGT-079 (free18): written or read only
            NoteNullStorage(false, desc.is_written ? 1u : 0u, stage.pgm_hash, u32(stage.sw_stage), binding.unified,
                            bind_base, bind_size);
        }
        b.buffers.push_back(info);
        b.write_sets.push_back(u8(Shader::Backend::StageSet(u32(stage.sw_stage)))); // SHD-002
        b.AppendStorageWrite(binding.unified++, in_place_storage_writes);
        ++binding.buffer;
    }
    (void)compute;
}

size_t NativeRenderer::TextureMemoSlot(const std::array<u64, 4>& raw_sharp, u32 flags) const {
    const u64 hash = NextMemoEnabled() ? MemoHash(raw_sharp.data(), raw_sharp.size(), flags)
        : XXH3_64bits_withSeed(raw_sharp.data(), sizeof(raw_sharp), flags);
    return hash & (Ctx().texture_memos.size() - 1);
}

bool NativeRenderer::QuietCheckOn() {
    // FEAT-SGT-079 (free18): on at a configured FREE of 2 or 3; SHADGT_RECORDER_B_QUIET_CHECK=0 off.
    static const bool on = [] {
        const char* env = std::getenv("SHADGT_RECORDER_B_QUIET_CHECK");
        return BookKept() && !(env && env[0] == '0');
    }();
    return on;
}

void NativeRenderer::QuietCheck(Native::ImageEntry& entry, const VideoCore::ImageInfo& info, u64 program) {
    // Under `mutex` (a draw in its stretch without it takes it here: counted as rare work).
    Native::LockTime::FreeTake(Native::LockTime::FreeRareWork);
    quiet_checks[0].fetch_add(1, std::memory_order_relaxed);
    const bool due = entry.from_cpu && registry->UploadDue(entry);
    if (due) quiet_checks[3].fetch_add(1, std::memory_order_relaxed);
    Native::ImageEntry* found = registry->Find(info, false, frame, false);
    const bool other = found && found != &entry;
    if (other) quiet_checks[1].fetch_add(1, std::memory_order_relaxed);
    const bool drawn = other && entry.from_cpu && !found->from_cpu;
    if (drawn) quiet_checks[2].fetch_add(1, std::memory_order_relaxed);
    if (!other && !due) return;
    static std::atomic<u32> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) >= 8) return;
    LOG_ERROR(Render_Vulkan,
              "FEAT-SGT-079 free18 quiet hit checked: program {:#018x} picture {:#x} {}x{} ({}, made by job {}, frame "
              "{}){}{}; this job {} owner {}",
              program, entry.info.guest_address, entry.info.size.width, entry.info.size.height,
              entry.from_cpu ? "a texture of memory" : "a drawn target", entry.made_job, entry.made_frame,
              due ? ", an upload due that the hit left out" : "",
              other ? fmt::format(", a fresh lookup finds another picture: {} {}x{} made by job {}",
                                  found->from_cpu ? "a texture of memory" : "a drawn target", found->info.size.width,
                                  found->info.size.height, found->made_job)
                    : std::string{},
              ClearedMetaJob(), ThreadOwner());
}
/// PERF-SGT-456: see BindTextures.
static bool QuietTextureBinds() {
    static const bool on = [] {
        const char* env = std::getenv("SHADGT_QUIET_TEXTURE_BIND");
        return !(env && env[0] == '0');
    }();
    return on;
}

void NativeRenderer::BindTextures(const Shader::Info& stage, const AmdGpu::Regs& regs,
                                  Shader::Backend::Bindings& binding, DrawBindings& b) {
    HitRun hit_run{*this}; // FEAT-SGT-079 (HITS): the quiet hits' stamps, applied at its end
    if (NextMemoEnabled() && stage.images.size() > 1 && !r.FrameDumpCollecting()) {
        // PERF-GT7-014 (C): the stage's texture memo slots are fetched into the cache first;
        // each slot's first touch was the costliest line of BindTextures (a 1.4 MB table).
        for (const auto& image_desc : stage.images) {
            const auto tsharp = image_desc.GetSharp(stage);
            if (tsharp.Address() == 0) {
                continue;
            }
            std::array<u64, 4> raw_sharp{};
            std::memcpy(raw_sharp.data(), &tsharp, sizeof(raw_sharp));
            const u32 memo_flags = u32(image_desc.is_written) | (u32(image_desc.is_array) << 1) |
                                   (u32(image_desc.is_depth) << 2) |
                                   (u32(image_desc.mip_fallback_mode) << 3) |
                                   ((image_desc.constant_mip_index & 0xff) << 6) |
                                   (image_desc.NumBindings(stage) << 16) |
                                   (u32(image_desc.post_op == Shader::SharpFetchPostOp::NativeCubeSampling) << 31);
            const char* line =
                reinterpret_cast<const char*>(&Ctx().texture_memos[TextureMemoSlot(raw_sharp, memo_flags)]);
            _mm_prefetch(line, _MM_HINT_T0);
            _mm_prefetch(line + 64, _MM_HINT_T0);
        }
    }
    if(SceneTrace::Id()) {
        std::string constants;
        for(size_t i=0;i<std::min<size_t>(stage.flattened_ud_buf.size(),128);++i)constants+=fmt::format(" {}:{:08x}",i,stage.flattened_ud_buf[i]);
        r.FrameDumpEvent(fmt::format("scene-stage id={} stage={} program={:#x} image_count={} sampler_count={} scalar_words={} captured_words={} values{}",SceneTrace::Id(),u32(stage.sw_stage),stage.pgm_hash,stage.images.size(),stage.samplers.size(),stage.flattened_ud_buf.size(),std::min<size_t>(stage.flattened_ud_buf.size(),128),constants));
    }
    // Local, F8-only Autopolis cascade-consumer trace. Never changes bindings.
    const bool trace_cascade = r.FrameDumpCollecting() &&
        stage.sw_stage == Shader::SwStage::Fragment &&
        std::ranges::any_of(stage.images, [&](const auto& image) {
            const auto address = image.GetSharp(stage).Address();
            return address == 0x100ca70000 || address == 0x2900000000 ||
                   address == 0x2920000000;
        });
    if (trace_cascade) {
        std::string values;
        for (size_t i = 0; i < std::min<size_t>(stage.flattened_ud_buf.size(), 384); ++i) {
            values += fmt::format(" {}:{:08x}@{:x}", i, stage.flattened_ud_buf[i],
                i < stage.flattened_ud_src.size() ? stage.flattened_ud_src[i] : 0);
        }
        r.FrameDumpEvent(fmt::format("cascade-reader ps {:#x} indices {} instances {}:{}",
            stage.pgm_hash, regs.num_indices, regs.num_instances.NumInstances(), values));
        for (const auto& sampler : stage.samplers) {
            const auto sharp = sampler.GetSharp(stage);
            std::array<u32, sizeof(sharp) / sizeof(u32)> words{};
            std::memcpy(words.data(), &sharp, sizeof(sharp));
            std::string raw;
            for (const auto word : words) raw += fmt::format(" {:08x}", word);
            std::array<u32,4> color{};
            const auto address = regs.ta_bc_base.Address() +
                u64(sharp.border_color_ptr.Value()) * sizeof(color);
            const bool custom = sharp.border_color_type.Value() == AmdGpu::BorderColor::Custom;
            const bool readable = custom && Core::RytyMemory::GuardedCopy(
                color.data(), reinterpret_cast<const void*>(address), sizeof(color));
            r.FrameDumpEvent(fmt::format(
                "cascade-sampler ps {:#x} compare {} lod {}..{} bias {} border {:#x} "
                "custom {} readable {} rgba {:08x}/{:08x}/{:08x}/{:08x} raw{}",
                stage.pgm_hash, sampler.is_depth, sharp.MinLod(), sharp.MaxLod(),
                sharp.LodBias(), address, custom, readable, color[0],color[1],color[2],color[3],raw));
        }
    }
#if !defined(NDEBUG)
    // DIAG-207 (SHADGT_NULL_TEXTURES=<hash>:<hex slot mask>): that program's chosen texture slots
    // are bound empty, to see which one carries a wrong colour. Recorder-side draws only.
    static const std::pair<u64, u64> null_textures = [] {
        const char* env = std::getenv("SHADGT_NULL_TEXTURES");
        if (!env || !*env) {
            return std::pair<u64, u64>{0, 0};
        }
        char* end{};
        const u64 hash = std::strtoull(env, &end, 16);
        const u64 mask = end && *end == ':' ? std::strtoull(end + 1, nullptr, 16) : ~u64{0};
        return std::pair<u64, u64>{hash, mask};
    }();
    u32 slot = 0;
#endif
    for (const auto& image_desc : stage.images) {
#if !defined(NDEBUG)
        const bool null_slot = null_textures.first != 0 && stage.pgm_hash == null_textures.first &&
                               slot < 64 && ((null_textures.second >> slot) & 1);
        ++slot;
#endif
        auto tsharp = image_desc.GetSharp(stage);
        Native::LockTime::LookupClock lookup_time{Native::LockTime::TexNoMemo}; // FEAT-SGT-079 (LOCKTIME)
        HitApply(); // FEAT-SGT-079 (HITS): the wide scene's match reads the last-use stamps
        MatchExperimentalCompositionTexture(tsharp, stage, image_desc, *registry);
        {
            // DIAG-186 (diagnosis, with SHADGT_DIAG_PROGRAM_TEXTURES=<hash>): where that program's
            // small textures' descriptors were read (guest address of the T#'s first dword), and
            // whether GPU work writes there (a region), every 120 frames.
            static const u64 watched = [] {
                const char* env = Common::DiagEnv("SHADGT_DIAG_PROGRAM_TEXTURES");
                return env && *env ? u64(std::strtoull(env, nullptr, 16)) : u64{0};
            }();
            if (watched != 0 && stage.pgm_hash == watched && frame % 120 == 0 &&
                u64(tsharp.width + 1) * (tsharp.height + 1) <= 64) {
                const u32 at = image_desc.sharp_fetch.offsets[0];
                const u64 src = at < stage.flattened_ud_src.size() ? stage.flattened_ud_src[at] : 0;
                const bool region = src != 0 && RegionOver(src, 32) != nullptr;
                LOG_WARNING(Render_Vulkan, "DIAG-186: frame {} program {:#x} T# {:#x} {}x{} from "
                            "flat dword {} read at {:#x} ({}); T# {:08x} {:08x} {:08x} {:08x}",
                            frame, stage.pgm_hash, tsharp.Address(), tsharp.width + 1,
                            tsharp.height + 1, at, src,
                            src == 0 ? "user data" : region ? "in a GPU-written region" : "guest memory",
                            reinterpret_cast<const u32*>(&tsharp)[0],
                            reinterpret_cast<const u32*>(&tsharp)[1],
                            reinterpret_cast<const u32*>(&tsharp)[2],
                            reinterpret_cast<const u32*>(&tsharp)[3]);
                // DIAG-187: what wrote the descriptor there, and what the GPU holds there.
                static u32 histories = 0;
                if (src != 0 && histories < 4) {
                    ++histories;
                    PrintHistory(src, 32);
                    Region* over = RegionOver(src, 32);
                    if (over && src >= over->begin && src + 32 <= over->end &&
                        refresh_probes.size() < 64) {
                        auto buffer = device->CreateBuffer(
                            {.size = 32,
                             .usage = Native::Rhi::BufferUsageStorage |
                                      Native::Rhi::BufferUsageTransferDst,
                             .memory = Native::Rhi::MemoryKind::Readback,
                             .name = "descriptor probe"});
                        if (buffer && buffer->Mapped()) {
                            Begin();
                            GlobalBarrier();
                            Ctx().stream.cmd.copyBuffer(
                                vk::Buffer{Handle<VkBuffer_T>(over->buffer->NativeHandle())},
                                vk::Buffer{Handle<VkBuffer_T>(buffer->NativeHandle())},
                                vk::BufferCopy{.srcOffset = src - over->begin,
                                               .dstOffset = 0,
                                               .size = 32});
                            GlobalBarrier();
                            refresh_probes.push_back(
                                {std::move(buffer), r.scheduler.CurrentTick() + 1, frame,
                                 fmt::format("region words of the T# read at {:#x}", src)});
                        }
                    }
                }
            }
        }
        const bool cube_sampling = image_desc.post_op == Shader::SharpFetchPostOp::NativeCubeSampling;
        const u32 num_bindings = image_desc.NumBindings(stage);
        const u32 first = static_cast<u32>(b.images.size());
        const bool storage = image_desc.is_written;
        const bool compute_stage = stage.sw_stage == Shader::SwStage::Compute; // PERF-GT7-009
        if (compute_stage) {
            if (HitRunOpen()) {
                HitCountCompute(num_bindings); // FEAT-SGT-079 (HITS): added when applied
            } else {
                ++stats.compute_texture_lookups;
                stats.compute_texture_bindings += num_bindings;
            }
        }
        // FIX-GT7-080: which descriptor of a compute stage each picture is bound to (SameTexelKey).
        const auto note_entry = [&](const Native::ImageEntry* entry) {
            if (!compute_stage) {
                return;
            }
            const size_t index = size_t(&image_desc - stage.images.data());
            if (b.image_entries.size() <= index) {
                b.image_entries.resize(index + 1, nullptr);
            }
            b.image_entries[index] = entry;
        };
        const auto add_write = [&] {
            b.write_sets.push_back(u8(Shader::Backend::StageSet(u32(stage.sw_stage)))); // SHD-002
            b.writes.push_back(vk::WriteDescriptorSet{
                .dstSet = VK_NULL_HANDLE,
                .dstBinding = binding.unified,
                .dstArrayElement = 0,
                .descriptorCount = num_bindings,
                .descriptorType =
                    storage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage,
                .pImageInfo = &b.images[first],
            });
            binding.unified += num_bindings;
        };
        // DIAG-213 (diagnosis, SHADGT_WATCH_SHADERS with SHADGT_DIAG_IMAGE_SLOTS=1): every 30th
        // frame, each image slot of a watched shader: its T# and what it was bound to.
        static const bool slot_log = Common::DiagEnv("SHADGT_DIAG_IMAGE_SLOTS") != nullptr &&
                                     Common::DiagEnv("SHADGT_WATCH_SHADERS") != nullptr;
        const bool log_slot = slot_log && frame % 30 == 0 && IsWatchedShader(stage.pgm_hash);
        // PERF-GT7-006: the slot's text is only made when it is logged (A, the reference, still
        // makes it for every slot, as before).
        const bool make_text = log_slot || !ReuseOn();
        const auto slot_text = [&](const auto& make_bound) {
            if (!make_text) {
                return;
            }
            const std::string bound = make_bound();
            if (log_slot) {
                LOG_WARNING(Render_Vulkan, "DIAG-213: frame {} program {:#x} slot {} T# {:#x} {}x{} "
                            "fmt {}/{} type {} levels {}-{} layers {}-{}{} -> {}", frame,
                            stage.pgm_hash, first, tsharp.Address(), tsharp.width + 1,
                            tsharp.height + 1, u32(tsharp.GetDataFmt()), u32(tsharp.GetNumberFmt()),
                            u32(tsharp.GetType()), u32(tsharp.base_level), u32(tsharp.last_level),
                            u32(tsharp.base_array), u32(tsharp.last_array),
                            image_desc.is_written ? " (store)" : "", bound);
            }
        };
        const auto bind_null = [&](u32 reason) {
            HitApply(); // FEAT-SGT-079 (HITS): a stand-in may be made
            if(SceneTrace::Id())r.FrameDumpEvent(fmt::format("scene-null-image id={} stage={} program={:#x} binding={} reason={} address={:#x}",SceneTrace::Id(),u32(stage.sw_stage),stage.pgm_hash,binding.unified,reason,tsharp.Address()));
            const vk::ImageView stand_in =
                image_desc.is_depth && !storage && num_bindings == 1 && !cube_sampling
                    ? DepthStandIn(image_desc.is_array, true) // FIX-GT7-133
                    : vk::ImageView{};
            for (u32 i = 0; i < num_bindings; ++i) {
                b.images.push_back({VK_NULL_HANDLE, stand_in, vk::ImageLayout::eGeneral});
            }
            NATIVE_DIAGNOSTIC(++stats.null_images);
            NATIVE_DIAGNOSTIC(++stats.null_reasons[reason]);
            if (storage && BookKept()) { // FEAT-SGT-079 (free18): a storage image bound to nothing (written)
                NoteNullStorage(true, reason, stage.pgm_hash, u32(stage.sw_stage), binding.unified, tsharp.Address(),
                                u64(tsharp.width + 1) << 32 | u64(tsharp.height + 1));
            }
            slot_text([&] { return fmt::format("NULL (reason {})", reason); }); // DIAG-213
            add_write();
        };
#if !defined(NDEBUG)
        if (null_slot) {
            static std::atomic<u32> logged{};
            if (logged++ < 16) {
                LOG_WARNING(Render_Vulkan, "DIAG-207: {:#x} texture slot {} bound empty",
                            stage.pgm_hash, slot - 1);
            }
            bind_null(0);
            continue;
        }
#endif
        // PERF-GT7-006: an empty T# (no address or format: ~0.8 a draw in GT7) is bound empty
        // before the memo is hashed; the memo never holds one.
        if (ReuseOn() && (tsharp.Address() == 0 ||
                          tsharp.GetDataFmt() == AmdGpu::DataFormat::FormatInvalid ||
                          !magic_enum::enum_contains(tsharp.GetDataFmt()) ||
                          !magic_enum::enum_contains(tsharp.GetNumberFmt()))) {
            NATIVE_DIAGNOSTIC(++stats.texture_lookups);
            lookup_time.Set(Native::LockTime::TexNull);
            bind_null(0);
            continue;
        }
        // OPT-002: the picture and views this T# resolved to last time.
        NATIVE_DIAGNOSTIC(++stats.texture_lookups);
        TextureMemo* memo = nullptr;
        std::array<u64, 4> raw_sharp{};
        static_assert(sizeof(tsharp) == sizeof(raw_sharp));
        std::memcpy(raw_sharp.data(), &tsharp, sizeof(raw_sharp));
        const u32 memo_flags = u32(storage) | (u32(image_desc.is_array) << 1) |
                               (u32(image_desc.is_depth) << 2) |
                               (u32(image_desc.mip_fallback_mode) << 3) |
                               ((image_desc.constant_mip_index & 0xff) << 6) |
                               (num_bindings << 16) | (u32(cube_sampling) << 31);
        if (num_bindings <= 4 && stage.pgm_hash != 0xaa3822a3 && !r.FrameDumpCollecting()) {
            memo = &Ctx().texture_memos[TextureMemoSlot(raw_sharp, memo_flags)];
            lookup_time.Set(Native::LockTime::TexMiss);
            // Revalidate the complete lookup/returned-image range before ever
            // dereferencing the old entry. Unmaps always invalidate it.
            if (memo->entry && memo->flags == memo_flags && memo->sharp == raw_sharp &&
                memo->generation != registry->Generation() + unmap_generation) {
                static const bool revalidate = [] {
                    const char* env = std::getenv("SHADGT_NATIVE_TEXTURE_REVALIDATE");
                    return !(env && env[0] == '0');
                }();
                const u64 registry_now = registry->Generation();
                const u64 unmap_now = unmap_generation.load(std::memory_order_acquire);
                const std::pair<VAddr, VAddr> range{memo->range_begin, memo->range_end};
                if (revalidate && memo->unmap_generation == unmap_now &&
                    registry_now - memo->registry_generation <= 256 &&
                    registry->Untouched(memo->registry_generation, {&range, 1})) {
                    memo->generation = registry_now + unmap_now;
                    memo->registry_generation = registry_now;
                }
            }
            if (memo->entry && memo->flags == memo_flags && memo->sharp == raw_sharp &&
                memo->generation == registry->Generation() + unmap_generation) {
                Native::ImageEntry* entry = memo->entry;
                if (g_v1_generations.load(std::memory_order_relaxed) && Native::LockTime::Timed()) [[unlikely]] V2ClassifyHit(*entry); // FEAT-SGT-079 (views2; free30: counted only when timed)
                // PERF-SGT-456 (SHADGT_QUIET_TEXTURE_BIND=0: off): a sampled picture with nothing
                // pending. Each call of the block below returns at its first test for it
                // (ApplyRewrite: no upload due, no rewrite, no stencil clear; SyncDepthTwin: a CPU
                // texture, or a drawn picture that can have no twin; RewrittenSmall: nothing
                // rewritten since seen; LayersRewritten: under 16 layers or 4 MB; RefreshSources:
                // sources clean), so none is called: 99% of 46,000 binds a frame in GT7's cockpit
                // view. A large layered texture's change check is still made, once (the block
                // makes it twice; the second finds the frame already checked).
                if (!storage) NoteSourcesRead(*entry); // FEAT-SGT-079 (free33): before the flag is read below
                bool quiet = QuietTextureBinds() && !storage && read_clean_sources &&
                             !Common::DiagnosticsBuilt && !Native::OrderedTiming::Enabled() &&
                             entry->rewrite == Native::ImageEntry::Rewrite::None &&
                             !entry->stencil_clear_pending &&
                             !entry->sources_dirty.load(std::memory_order_relaxed) &&
                             // PERF-SGT-062: work queued ahead in this bind may still set
                             // one of these flags when it is committed.
                             !Ctx().commit.Pending();
                // FEAT-SGT-079 (free30): the sources flag clear for a later job's copy is not clear for this job: it
                // looks again as of its job (RefreshSources), not quiet.
                // The flag was read clear above; the fence makes a later job's take of it seen with its job. Such
                // a bind stays quiet and only its sources are looked at (below), so it adds no other work.
                bool sources_asof = false;
                if (quiet) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (const u64 cleared = entry->sources_clear_job.load(std::memory_order_relaxed); cleared != 0) {
                        if (const u64 asof = SourcesAsOfJob(); asof != 0 && cleared > asof) {
                            sources_asof = true;
                            Native::LockTime::Count(Native::LockTime::g_free_phase.src_not_quiet);
                        }
                    }
                }
                if (quiet && entry->from_cpu) {
                    quiet = !entry->needs_upload.load(std::memory_order_acquire) &&
                            entry->gpu_rewritten.load(std::memory_order_relaxed) <=
                                entry->rewrite_seen;
                    if (quiet && entry->info.resources.layers >= 16 &&
                        entry->info.guest_size > (4ull << 20)) {
                        // FEAT-SGT-079 (HITS): counted only (HitShared adds to a count). FEAT-SGT-079 (free3):
                        // the check writes the picture's books only when it applies a change (marked there).
                        if (HitRunOpen()) HitShared(0);
                        quiet = !registry->LayersRewritten(*entry, frame); // FEAT-SGT-079 (free3): marked inside, at a change only
                    }
                } else if (quiet) {
                    quiet = !(entry->image &&
                              entry->possible_depth_twin.load(std::memory_order_acquire));
                }
                lookup_time.Set(quiet ? Native::LockTime::TexQuiet : Native::LockTime::TexHitBusy);
                // FEAT-SGT-079 (free18, SHADGT_RECORDER_B_QUIET_CHECK): 1 in 4096 quiet hits (per thread) checked against a
                // fresh lookup under `mutex` (no level-1 window to compare against).
                if (quiet && QuietCheckOn()) [[unlikely]] {
                    static thread_local u32 quiet_seen = 0;
                    if ((++quiet_seen & 4095) == 0) { // rare: the check holds `mutex` to the draw's end
                        HitApply();
                        QuietCheck(*entry, VideoCore::TextureCache::ImageDesc{tsharp, image_desc}.info, stage.pgm_hash);
                    }
                }                // FEAT-SGT-079 (HITS): a quiet hit records its stamps; one with work applies the
                // records first and stamps in place, as before.
                const bool hit_record = quiet && HitRunOpen();
                if (hit_record) {
                    HitStampTexture(*entry, !storage && !entry->from_cpu && OneOffTrackOn());
                } else {
                    HitApply();
                    Native::LockTime::NoteOrdered(Native::LockTime::OrdStamp); // FEAT-SGT-079 (ordered1)
                    Native::StampUse(*entry, frame); // FEAT-SGT-079 (stamps1)
                }
#if !defined(NDEBUG)
                if (Native::WatchedTexture(entry->info.guest_address,
                                           entry->info.guest_address + 1)) {
                    WatchBind(*entry, tsharp, storage, true, stage.pgm_hash); // FIX-157
                    NoteCheckerboardRead(entry->info.guest_address, stage.pgm_hash,
                                         storage); // DIAG-GTS-509
                }
#endif
                SeqBind(*entry, tsharp, storage, stage.pgm_hash, !hit_record); // DIAG-208 (diagnosis)
                if (!quiet) {
                    if (!storage && entry->from_cpu) registry->LayersRewritten(*entry, frame);
                    ApplyRewrite(*entry); // NAT-120
                    SyncDepthTwin(*entry); // FIX-212
                    if (!storage) {
                        if (entry->from_cpu && registry->RewrittenSmall(*entry)) {
                            ++stats.small_rewrites; // FIX-202
                        }
                        if (entry->from_cpu) {
                            registry->LayersRewritten(*entry, frame); // FIX-221
                        }
                        RefreshSources(*entry); // NAT-104 (FIX-197: targets too)
                    } else if (PartSyncOn()) {
                        RefreshSources(*entry); // FIX-210: a store counts as writing all of it
                    }
                } else if (sources_asof) {
                    RefreshSources(*entry); // FEAT-SGT-079 (free30): as of this job (the flag a later job took)
                }
                for (u32 i = 0; i < num_bindings; ++i) {
                    b.images.push_back({VK_NULL_HANDLE, memo->views[i], vk::ImageLayout::eGeneral});
                }
                (storage ? b.stored : b.sampled).push_back(entry);
                if (!storage && one_off_observer) {
                    if (hit_record) HitShared(1); // FEAT-SGT-079 (HITS): a test observer's books
                    one_off_observer->Sampled(entry->info.guest_address);
                }
                note_entry(entry);
                slot_text([&] {
                    return fmt::format("{} {:#x} {}x{} v{} (memo)",
                                       entry->from_cpu ? "texture" : "target",
                                       entry->info.guest_address, entry->info.size.width,
                                       entry->info.size.height, entry->write_version.load());
                }); // DIAG-213
                add_write();
                NATIVE_DIAGNOSTIC(++stats.texture_memo_hits);
                NATIVE_DIAGNOSTIC(stats.compute_texture_hits += compute_stage ? 1 : 0);
                continue;
            }
        }
        HitApply(); // FEAT-SGT-079 (HITS): a registry lookup reads and writes the stamps
        const auto data_fmt = tsharp.GetDataFmt();
        const auto num_fmt = tsharp.GetNumberFmt();
        if (tsharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid ||
            !magic_enum::enum_contains(data_fmt) || !magic_enum::enum_contains(num_fmt)) {
            bind_null(0);
            continue;
        }
        if (!r.memory->IsValidGpuMapping(tsharp.Address(), 0)) {
            bind_null(1);
            continue;
        }
        if (LiverpoolToVK::TrySurfaceFormat(data_fmt, num_fmt) == vk::Format::eUndefined) {
            bind_null(2);
            continue;
        }
        if (const auto geometry_error =
                VideoCore::CheckImageDescriptorGeometry(tsharp, r.instance.GetImageLimits());
            geometry_error != VideoCore::ImageDescriptorGeometryError::None) {
            // FIX-GT7-076 (diagnosis): the first rejected sample counts, to tell a garbage T#
            // from a real 16-sample texture.
            if (geometry_error == VideoCore::ImageDescriptorGeometryError::SampleCount) {
                static std::atomic<u32> sample_rejects{0};
                if (sample_rejects.fetch_add(1, std::memory_order_relaxed) < 8) {
                    std::array<u64, 4> words{};
                    std::memcpy(words.data(), &tsharp, sizeof(words));
                    LOG_WARNING(Render_Vulkan,
                                "FIX-GT7-076: T# with {} samples bound empty, shader {:#x}, "
                                "address {:#x}, {}x{} type {} tile {} fmt {}/{}, words {:016x} "
                                "{:016x} {:016x} {:016x}",
                                tsharp.NumSamples(), stage.pgm_hash, tsharp.Address(),
                                tsharp.width + 1, tsharp.height + 1, u32(tsharp.GetType()),
                                u32(tsharp.GetTileMode()), u32(tsharp.GetDataFmt()),
                                u32(tsharp.GetNumberFmt()), words[0], words[1], words[2],
                                words[3]);
                }
            }
            bind_null(3);
            continue;
        }
        VideoCore::TextureCache::ImageDesc desc{tsharp, image_desc};
        const bool original_backing=HasImageBacking(desc.info.guest_address,desc.info.guest_size);
        const u64 original_address=desc.info.guest_address;
        const u32 original_first_mip=desc.view_info.range.base.level;
        const bool resident_view=!original_backing && !storage && !cube_sampling && num_bindings==1 &&
            image_desc.mip_fallback_mode==Shader::MipStorageFallbackMode::None &&
            RebaseResidentPrtView(desc,[&](u64 address,u64 bytes){return HasImageBacking(address,bytes);});
        if (resident_view && SceneTrace::Id()) r.FrameDumpEvent(fmt::format(
            "scene-prt-resident-view id={} program={:#x} original={:#x} first_mip={} resolved={:#x} bytes={} size={}x{} levels={}",
            SceneTrace::Id(),stage.pgm_hash,original_address,original_first_mip,desc.info.guest_address,
            desc.info.guest_size,desc.info.size.width,desc.info.size.height,desc.info.resources.levels));
        const auto trace_rejected_backing = [&](const char* failure) {
#ifdef _WIN32
            if (!SceneTrace::Id()) return;
            static thread_local u64 observed_frame=~u64{};
            static thread_local std::vector<std::pair<u64,u64>> seen;
            if (observed_frame!=frame) { observed_frame=frame; seen.clear(); }
            const std::pair<u64,u64> key{desc.info.guest_address,desc.info.guest_size};
            if (std::find(seen.begin(),seen.end(),key)!=seen.end() || seen.size()>=64) return;
            seen.push_back(key);
            const auto snapshot=SceneResidency::Observe(key.first,key.second,[](u64 address,SceneResidency::Region& region) {
                MEMORY_BASIC_INFORMATION info{};
                if (!VirtualQuery(reinterpret_cast<const void*>(address),&info,sizeof(info))) return false;
                const auto begin=reinterpret_cast<u64>(info.BaseAddress);
                if (info.RegionSize>std::numeric_limits<u64>::max()-begin) return false;
                region={begin,begin+info.RegionSize,info.State,info.Protect,info.Type};
                return true;
            });
            const auto total=SceneResidency::Cover(snapshot,key.first,key.second);
            r.FrameDumpEvent(fmt::format("scene-rejected-backing id={} failure={} program={:#x} binding={} address={:#x} bytes={} tile={} prt={} size={}x{} levels={} layers={} view_base_mip={} view_last_mip={} min_lod={} cached_image={} observed={} committed={} complete={} query_failed={} invalid={} raw={:016x}/{:016x}/{:016x}/{:016x}",
                SceneTrace::Id(),failure,stage.pgm_hash,binding.unified,key.first,key.second,
                u32(desc.info.tile_mode),AmdGpu::IsPrt(desc.info.array_mode),desc.info.size.width,desc.info.size.height,
                desc.info.resources.levels,desc.info.resources.layers,u32(tsharp.base_level),u32(tsharp.last_level),
                float(tsharp.min_lod)/256.0f,registry->HasImageAt(key.first),total.observed,total.committed,snapshot.Complete(),
                snapshot.query_failed,snapshot.invalid,raw_sharp[0],raw_sharp[1],raw_sharp[2],raw_sharp[3]));
            for (const auto& region:snapshot.regions) {
                r.FrameDumpEvent(fmt::format("scene-backing-region id={} address={:#x} begin={:#x} end={:#x} state={:#x} protect={:#x} type={:#x}",
                    SceneTrace::Id(),key.first,region.begin,region.end,region.state,region.protect,region.type));
            }
            for (u32 mip=0;mip<std::min<u32>(desc.info.resources.levels,desc.info.mips_layout.size());++mip) {
                const auto& layout=desc.info.mips_layout[mip];
                const auto coverage=SceneResidency::Cover(snapshot,key.first+layout.offset,layout.size);
                r.FrameDumpEvent(fmt::format("scene-backing-mip id={} address={:#x} mip={} offset={} bytes={} observed={} committed={} complete={}",
                    SceneTrace::Id(),key.first,mip,layout.offset,layout.size,coverage.observed,coverage.committed,coverage.complete));
            }
#endif
        };
        // A valid base address is not sufficient: stale optional descriptors can
        // span gigabytes beyond their allocation. Reject before image creation,
        // guest-memory import, staging allocation or a detiling dispatch.
        if (!original_backing && !resident_view) {
            trace_rejected_backing("span");
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
                LOG_WARNING(Render_Vulkan,
                    "IMAGE-BACKING: rejected ps/vs {:#x} image {:#x}+{:#x} {}x{}x{} pitch {} "
                    "mips {} layers {} tile {} bits {}; raw {:016x} {:016x} {:016x} {:016x}",
                    stage.pgm_hash, desc.info.guest_address, desc.info.guest_size,
                    desc.info.size.width, desc.info.size.height, desc.info.size.depth,
                    desc.info.pitch, desc.info.resources.levels, desc.info.resources.layers,
                    u32(desc.info.tile_mode), desc.info.num_bits,
                    raw_sharp[0], raw_sharp[1], raw_sharp[2], raw_sharp[3]);
            }
            bind_null(4);
            continue;
        }

        // FIX-046: an image must start inside the guest address space. FIX-081: GT Sport's grass
        // shader reads garbage T#s from one slot when the texture is unused; from there only an
        // image the game already made is bound.
        if (!r.IsMappedStart(desc.info.guest_address)) {
            trace_rejected_backing("start");
            bind_null(4);
            continue;
        }
        if (stage.pgm_hash == 0xaa3822a3 && image_desc.sharp_fetch.offsets[0] == 109 &&
            !registry->HasImageAt(desc.info.guest_address)) {
            bind_null(5);
            continue;
        }
        // FIX-GT7-184: a texture that would be made now over memory with no committed page, no
        // region the GPU wrote and no picture the GPU drew is bound empty, as FIX-GT7-068 does
        // for buffers. Nothing can be read for it: its upload copied zeros for its whole size
        // (NAT-042). IsMappedStart only tells that the start is in the guest arena, and the
        // geometry check allows up to 4 GiB. GT7's pixel shader 0x2a265dff (a 720x540
        // depth-to-distance pass) declares two textures it reads in a branch that is off in
        // races; the game leaves their slots as they were, and they hold whatever was there,
        // floats among them: a T# at 0x3f80000000 (1.0f) of 1x129 with 6 mips and 0x2ac00000
        // bytes, or of 1x385 with 5 or 6 mips and 0xaa000000 or 0xaa800000 bytes, with or
        // without the PS4 Pro mode. Each time the renderer made one of those and uploaded its
        // 0.7 or 2.7 GiB of zeros, the GPU device was lost right after (RyGT-Team/rygt7 issue
        // 54, on an RTX 3070 Ti; VK_EXT_device_fault: a write to an invalid address). Which
        // write faults is not known. Smaller ones pass at a price: a 1.3 GiB one was followed
        // by a 757 ms frame on an RTX 4070. An empty slot is not a zero-filled texture in every
        // respect (alpha 0 where a format without alpha gave 1, no swizzle, sizes of 0, the
        // depth stand-in for a depth compare): that only shows to a shader that reads it. From
        // 4 MB, as FIX-GT7-068: below, the zero-filled texture costs little and stays. The test
        // runs at each bind, so a texture whose memory is mapped later, or whose range a target
        // is drawn into later, is made then. SHADGT_NATIVE_UNREADABLE_TEXTURES=0: as before.
        static const bool unreadable_textures = [] {
            const char* env = std::getenv("SHADGT_NATIVE_UNREADABLE_TEXTURES");
            return !(env && env[0] == '0');
        }();
        Native::ImageEntry* entry = nullptr;
        if (unreadable_textures && !storage && desc.info.guest_size >= 4_MB) {
            entry = registry->Find(desc.info, false, frame, false);
            if (!entry && NothingToRead(desc.info)) {
                static std::atomic<u32> logged{};
                if (Sample(logged)) {
                    LOG_WARNING(Render_Vulkan,
                                "FIX-GT7-184: texture {:#x}+{:#x} ({}x{}, pitch {}, {} mips, {} "
                                "layers, tile {}, {}) of shader {:#x} has no mapped page and "
                                "nothing the GPU wrote; bound empty; T# {:016x} {:016x} {:016x} "
                                "{:016x}",
                                desc.info.guest_address, desc.info.guest_size,
                                desc.info.size.width, desc.info.size.height, desc.info.pitch,
                                desc.info.resources.levels, desc.info.resources.layers,
                                u32(desc.info.tile_mode), vk::to_string(desc.info.pixel_format),
                                stage.pgm_hash, raw_sharp[0], raw_sharp[1], raw_sharp[2],
                                raw_sharp[3]);
                }
                bind_null(7);
                continue;
            }
        }
        if (!entry) {
            entry = registry->Find(desc.info, storage, frame);
        }
        if (!entry) {
            bind_null(6);
            continue;
        }
        // A sampled-only fallback must never become a writable storage image.
        if (storage && !(vk::ImageUsageFlags{entry->backend_usage} &
                         vk::ImageUsageFlagBits::eStorage)) {
            bind_null(7);
            continue;
        }
#if !defined(NDEBUG)
        if (Native::WatchedTexture(desc.info.guest_address, desc.info.guest_address + 1)) {
            WatchBind(*entry, tsharp, storage, false, stage.pgm_hash); // FIX-157 (diagnosis)
            NoteCheckerboardRead(entry->info.guest_address, stage.pgm_hash,
                                 storage); // DIAG-GTS-509
        }
#endif
        SeqBind(*entry, tsharp, storage, stage.pgm_hash); // DIAG-208 (diagnosis)
        if (!storage && entry->from_cpu) registry->LayersRewritten(*entry, frame);
        ApplyRewrite(*entry); // NAT-120 (NAT-133: textures too)
        SyncDepthTwin(*entry); // FIX-212
        if (!storage && r.FrameDumpCollecting()) {
            // FIX-152 (diagnosis): SHADGT_FRAME_DUMP_ALL_TEXTURES=1 dumps uploaded ones too.
            static const bool dump_all = [] {
                const char* env = Common::DiagEnv("SHADGT_FRAME_DUMP_ALL_TEXTURES");
                return env && env[0] == '1';
            }();
            if (VideoCore::FullFrameDump() || dump_all || !entry->from_cpu || SceneTrace::Id()) {
                auto key = Rasterizer::FrameDumpTextureKey(desc.info); // NAT-123
                if (std::ranges::find(dump_textures, key, &decltype(dump_textures)::value_type::first) ==
                    dump_textures.end()) {
                    dump_textures.emplace_back(std::move(key), entry);
                }
            }
        }
        if (!storage) {
            if (entry->from_cpu && registry->RewrittenSmall(*entry)) {
                ++stats.small_rewrites; // FIX-202
            }
            if (entry->from_cpu) {
                registry->LayersRewritten(*entry, frame); // FIX-221
            }
            // (part of the textures' time; reported apart; OPT-001: on timed draws only)
            PhaseClock sources_clock{stats.phase_ns[4]};
            NoteSourcesRead(*entry); // FEAT-SGT-079 (free33)
            RefreshSources(*entry); // NAT-104 (FIX-197: targets too)
        } else if (PartSyncOn()) {
            RefreshSources(*entry); // FIX-210: a store counts as writing all of it
        }
        const auto fallback = image_desc.mip_fallback_mode;
        for (u32 i = 0; i < num_bindings; ++i) {
            auto view_info = desc.view_info;
            if (fallback == Shader::MipStorageFallbackMode::ConstantIndex) {
                view_info.range.base.level += image_desc.constant_mip_index;
                view_info.range.extent.levels = 1;
            } else if (fallback == Shader::MipStorageFallbackMode::DynamicIndex) {
                view_info.range.base.level += i;
                view_info.range.extent.levels = 1;
            }
            const vk::ImageView view =
                View(*entry, view_info, storage ? ViewUse::Storage
                                               : cube_sampling ? ViewUse::CubeSampled
                                                           : ViewUse::Sampled);
            if(SceneTrace::Id())r.FrameDumpEvent(fmt::format("scene-image id={} stage={} program={:#x} binding={} element={} storage={} comparison={} requested={:#x} actual={:#x} format={} size={}x{} levels={} layers={} view_mip={}+{} view_layer={}+{} min_lod={} fallback={} version={} dirty={} from_cpu={}",SceneTrace::Id(),u32(stage.sw_stage),stage.pgm_hash,binding.unified,i,storage,image_desc.is_depth,desc.info.guest_address,entry->info.guest_address,u32(entry->info.pixel_format),entry->info.size.width,entry->info.size.height,entry->info.resources.levels,entry->info.resources.layers,view_info.range.base.level,view_info.range.extent.levels,view_info.range.base.layer,view_info.range.extent.layers,view_info.min_lod,u32(fallback),entry->write_version.load(),entry->needs_upload.load(),entry->from_cpu));
            if (trace_cascade) {
                r.FrameDumpEvent(fmt::format(
                    "cascade-view ps {:#x} requested {:#x} {}x{} mips {} layers {} "
                    "actual {:#x} {}x{} mips {} layers {} from-cpu {} depth {} "
                    "view mip {}+{} layer {}+{} min-lod {} comparison {} raw {:016x}/{:016x}/{:016x}/{:016x} "
                    "version {} uploads {} dirty {} kept {} tracked {} guest-modified {}",
                    stage.pgm_hash, desc.info.guest_address, desc.info.size.width, desc.info.size.height,
                    desc.info.resources.levels, desc.info.resources.layers, entry->info.guest_address,
                    entry->info.size.width, entry->info.size.height, entry->info.resources.levels,
                    entry->info.resources.layers, entry->from_cpu, bool(entry->info.props.is_depth),
                    view_info.range.base.level, view_info.range.extent.levels,
                    view_info.range.base.layer, view_info.range.extent.layers, view_info.min_lod,
                    image_desc.is_depth, raw_sharp[0],raw_sharp[1],raw_sharp[2],raw_sharp[3],
                    entry->write_version.load(),entry->total_uploads.load(),entry->needs_upload.load(),
                    entry->kept.load(),entry->guest_writes_tracked,entry->guest_modified.load()));
            }
            if (storage && !view && BookKept()) [[unlikely]] { // FEAT-SGT-079 (free18): a picture, no view
                NoteNullStorage(true, 8, stage.pgm_hash, u32(stage.sw_stage), binding.unified, entry->info.guest_address,
                                u64(entry->info.size.width) << 32 | entry->info.size.height);
            }
            b.images.push_back({VK_NULL_HANDLE, view, vk::ImageLayout::eGeneral});
        }
        if (memo) {
            // OPT-002: remembered for the next draws reading this T# the same way.
            memo->sharp = raw_sharp;
            memo->flags = memo_flags;
            memo->entry = entry;
            for (u32 i = 0; i < num_bindings; ++i) {
                memo->views[i] = b.images[first + i].imageView;
            }
            memo->registry_generation = registry->Generation();
            memo->unmap_generation = unmap_generation.load(std::memory_order_acquire);
            memo->generation = memo->registry_generation + memo->unmap_generation;
            // PERF-GT7-047: what Find looked at, and the picture it answered with.
            memo->range_begin = std::min(desc.info.guest_address, entry->info.guest_address);
            memo->range_end =
                std::max(desc.info.guest_address + std::max<u64>(desc.info.guest_size, 1),
                         entry->info.guest_address + std::max<u64>(entry->info.guest_size, 1));
        }
        (storage ? b.stored : b.sampled).push_back(entry);
        if (!storage && one_off_observer) one_off_observer->Sampled(entry->info.guest_address);
        note_entry(entry);
        slot_text([&] {
            return fmt::format("{} {:#x} {}x{} v{}", entry->from_cpu ? "texture" : "target",
                               entry->info.guest_address, entry->info.size.width,
                               entry->info.size.height, entry->write_version.load());
        }); // DIAG-213
        add_write();
    }
    HitApply(); // FEAT-SGT-079 (HITS): samplers are not converted
    for (const auto& sampler : stage.samplers) {
        auto ssharp = ReadBindingSampler(sampler, stage, copy_literal_samplers);
        if (!ssharp.Valid() || (ssharp.border_color_type.Value() == AmdGpu::BorderColor::Custom &&
                                regs.ta_bc_base.Address() == 0)) {
            ssharp = AmdGpu::Sampler{};
        }
        if(SceneTrace::Id())r.FrameDumpEvent(fmt::format("scene-sampler id={} stage={} program={:#x} binding={} comparison={} compare_op={} min_lod={} max_lod={} original_bias={} sanitized_bias={} effective_bias={} effective_max_lod={} mip_filter={} min_filter={} mag_filter={} anisotropy={} clamp={}/{}/{} border={}",SceneTrace::Id(),u32(stage.sw_stage),stage.pgm_hash,binding.unified,sampler.is_depth,u32(ssharp.depth_compare_func.Value()),ssharp.MinLod(),ssharp.MaxLod(),sampler.GetSharp(stage).LodBias(),ssharp.LodBias(),std::min(ssharp.LodBias(),r.instance.MaxSamplerLodBias()),std::max(ssharp.MinLod(),ssharp.MaxLod()),u32(ssharp.mip_filter.Value()),u32(ssharp.xy_min_filter.Value()),u32(ssharp.xy_mag_filter.Value()),ssharp.MaxAniso(),u32(ssharp.clamp_x.Value()),u32(ssharp.clamp_y.Value()),u32(ssharp.clamp_z.Value()),u32(ssharp.border_color_type.Value())));
        // DIAG-235 (diagnosis, SHADGT_DIAG_HS_SAMPLERS=1): hull shader samplers, 40 at most.
        static const bool diag235 = Common::DiagEnv("SHADGT_DIAG_HS_SAMPLERS") != nullptr;
        static u32 diag235_lines = 0;
        if (diag235 && stage.sw_stage == Shader::SwStage::TessellationControl && diag235_lines < 40) {
            ++diag235_lines;
            LOG_WARNING(Render_Vulkan, "DIAG-235: hs {:#x} S# unnorm {} mip_filter {} xy_min {} "
                        "xy_mag {} min_lod {} max_lod {} lod_bias {}",
                        stage.pgm_hash, u32(ssharp.force_unnormalized.Value()),
                        u32(ssharp.mip_filter.Value()), u32(ssharp.xy_min_filter.Value()),
                        u32(ssharp.xy_mag_filter.Value()), ssharp.MinLod(), ssharp.MaxLod(),
                        u32(ssharp.lod_bias.Value()));
        }
        b.images.push_back({SamplerFor(ssharp, regs.ta_bc_base, sampler.is_depth,
                                       sampler.explicit_lod),
                            VK_NULL_HANDLE,
                            vk::ImageLayout::eGeneral});
        b.write_sets.push_back(u8(Shader::Backend::StageSet(u32(stage.sw_stage)))); // SHD-002
        b.writes.push_back(vk::WriteDescriptorSet{
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = binding.unified++,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eSampler,
            .pImageInfo = &b.images.back(),
        });
    }
}

// FIX-GT7-133: an empty T# (address 0) sampled with a depth comparison was bound as a null
// descriptor, which reads 0 whatever the sampler says, so every comparison failed: "in shadow".
// On the console the texture unit still applies the sampler's addressing, and outside [0, 1] a
// border-clamped sampler returns its border colour. GT7's Scapes backdrop shades the ground the
// car's cascade doesn't cover with a fallback shadow map that is such an empty 1x1 T#, its matrix
// putting every point far outside, under a white-bordered, less-equal sampler: lit on the console,
// in full shadow here. All the ground around the car was about six times too dark (a pale
// rectangle where the car's cascade lit it, a dark band where the ground ended). A 1x1 depth image
// at the far depth (1.0: nothing in front, as an absent shadow map means) now stands in for such
// T#s; at 0, the strip of ground the matrix puts inside [0, 1] stayed a thin dark line across the
// road. SHADGT_NATIVE_DEPTH_STAND_IN=0: null descriptors, as before.
bool NativeRenderer::DepthStandInOn() {
    static const bool on = [] {
        const char* env = std::getenv("SHADGT_NATIVE_DEPTH_STAND_IN");
        return !(env && env[0] == '0');
    }();
    return on;
}

vk::ImageView NativeRenderer::DepthStandIn(bool array, bool may_create) {
    if (!DepthStandInOn()) {
        return {};
    }
    const u32 i = array ? 1 : 0;
    if (const VkImageView ready = depth_stand_in_handles[i].load(std::memory_order_acquire)) {
        return vk::ImageView{ready};
    }
    if (!may_create) {
        return {};
    }
    Native::LockTime::FreeTake(Native::LockTime::FreeRareWork); // FEAT-SGT-079 (free7): made once, under `mutex`
    if (!depth_stand_in) {
        depth_stand_in = device->CreateImage({
            .dim = Native::Rhi::ImageDim::D2,
            .format = Native::Rhi::FormatFromVk(VK_FORMAT_D32_SFLOAT),
            .width = 1,
            .height = 1,
            .layers = 1,
            .mips = 1,
            .usage = Native::Rhi::ImageUsageSampled | Native::Rhi::ImageUsageTransferDst,
            .name = "native depth stand-in",
        });
        if (!depth_stand_in) {
            return {};
        }
        Stream& s = Begin();
        EndRendering();
        std::vector<u64> s5_inited; // FEAT-SGT-079 (S5)
        const bool s5 = s5_books.load(std::memory_order_relaxed) != nullptr;
        RecordInits(s, S6DepthStandIn, s5 ? &s5_inited : nullptr); // FEAT-SGT-079 (S6)
        if (s5) S5Inited(s, s5_inited);
        s.cmd.clearDepthStencilImage(
            vk::Image{Handle<VkImage_T>(depth_stand_in->NativeHandle())}, vk::ImageLayout::eGeneral,
            vk::ClearDepthStencilValue{1.0f, 0},
            vk::ImageSubresourceRange{.aspectMask = vk::ImageAspectFlagBits::eDepth,
                                      .baseMipLevel = 0,
                                      .levelCount = 1,
                                      .baseArrayLayer = 0,
                                      .layerCount = 1});
        GlobalBarrier();
        LOG_WARNING(Render_Vulkan, "FIX-GT7-133: a 1x1 depth image at 1.0 stands in for empty T#s "
                    "sampled with a depth comparison (frame {})", frame);
    }
    auto& view = depth_stand_in_views[i];
    if (!view) {
        view = device->CreateImageView(
            depth_stand_in.get(),
            Native::Rhi::ImageViewDesc{.dim = array ? Native::Rhi::ViewDim::D2Array
                                                    : Native::Rhi::ViewDim::D2,
                                       .aspect = Native::Rhi::AspectDepth});
        if (!view) {
            return {};
        }
    }
    const VkImageView handle = Handle<VkImageView_T>(view->NativeHandle());
    depth_stand_in_handles[i].store(handle, std::memory_order_release);
    return vk::ImageView{handle};
}

void NativeRenderer::EnsureAheadArena() {
    if (ahead_arena.tried) return;
    ahead_arena.tried = true;
    // PERF-GTS-377 (SHADGT_AHEAD_UPLOAD_MB, 0 = off): a race draw's constants (about 550 bytes,
    // 25 to 34 MB a second) were hashed, copied to upload memory and copied again as a
    // reference by the recorder at commit: about 1.0 us of the 8.2 us a draw costs it.
    const char* env = std::getenv("SHADGT_AHEAD_UPLOAD_MB");
    // PERF-GTS-407: 128 MB unless set (0 = off).
    const u64 megabytes = env && *env ? std::strtoull(env, nullptr, 10) : 128;
    if (megabytes == 0) return;
    const u64 capacity = std::bit_ceil(std::clamp<u64>(megabytes, 16, 1024)) << 20;
    auto buffer = device->CreateBuffer({
        .size = capacity,
        .usage = Native::Rhi::BufferUsageStorage | Native::Rhi::BufferUsageUniform |
                 Native::Rhi::BufferUsageIndex | Native::Rhi::BufferUsageVertex |
                 Native::Rhi::BufferUsageIndirect | Native::Rhi::BufferUsageTransferSrc,
        .memory = Native::Rhi::MemoryKind::Upload,
        .name = "native ahead upload",
    });
    if (!buffer || !buffer->Mapped()) {
        LOG_WARNING(Render_Vulkan, "PERF-GTS-377: no {} MB ahead upload arena", capacity >> 20);
        return;
    }
    const u64 segments = capacity >> AheadArena::SegmentBits;
    ahead_arena.busy = std::make_unique<std::atomic<u64>[]>(segments);
    for (u64 i = 0; i < segments; ++i) ahead_arena.busy[i].store(0, std::memory_order_relaxed);
    ahead_arena.capacity = capacity;
    ahead_arena.handle = vk::Buffer{Handle<VkBuffer_T>(buffer->NativeHandle())};
    u8* const mapped = buffer->Mapped();
    ahead_arena.buffer = std::move(buffer);
    ahead_arena.mapped.store(mapped, std::memory_order_release);
    LOG_INFO(Render_Vulkan, "PERF-GTS-377: job threads copy draw constants into a {} MB arena",
             capacity >> 20);
}

bool NativeRenderer::AheadAllocate(u32 size, u64& position, u8*& data) {
    auto& arena = ahead_arena;
    u8* const mapped = arena.mapped.load(std::memory_order_acquire);
    if (!mapped || size == 0 || size > (u64{1} << AheadArena::SegmentBits)) return false;
    const u64 bytes = Common::AlignUp<u64>(size, AheadArena::Align);
    const u64 capacity = arena.capacity;
    u64 pos = 0, offset = 0;
    for (u32 attempt = 0;; ++attempt) {
        // The claim first, then the look at the segments (the recorder marks a segment first
        // and then looks at the head): one of the two always sees the other.
        pos = arena.head.fetch_add(bytes, std::memory_order_seq_cst);
        offset = pos & (capacity - 1);
        if (offset + bytes <= capacity) break; // else it straddles the end: claim again
        if (attempt == 2) return false;
    }
    auto* const semaphore = r.scheduler.GetWorkSemaphore();
    u64 known = semaphore->KnownGpuTick();
    const u64 first = offset >> AheadArena::SegmentBits;
    const u64 last = (offset + bytes - 1) >> AheadArena::SegmentBits;
    const u64 lap = pos / capacity;
    bool asked = false;
    for (u64 segment = first; segment <= last; ++segment) {
        // A segment's mark is the lap and the GPU tick of the last bytes bound in it. Bytes
        // of this lap are other claims, beside this one: only an earlier lap's can lie under
        // it. (Without the lap, the draws just bound in the segment being filled refused 30
        // to 45% of the copies.)
        const u64 mark = arena.busy[segment].load(std::memory_order_seq_cst);
        if ((mark >> AheadArena::TickBits) >= lap) continue;
        const u64 tick = mark & AheadArena::TickMask;
        if (tick > known && !asked) {
            semaphore->Refresh(); // the known tick is only as new as the last question
            known = semaphore->KnownGpuTick();
            asked = true;
        }
        if (tick > known) {
            arena.refused.fetch_add(1, std::memory_order_relaxed);
            return false; // the GPU has not run what was bound there
        }
    }
    position = pos;
    data = mapped + offset;
    arena.copied.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// FEAT-SGT-079 (free2): the arena's counters (statistics): an atomic add with
// SHADGT_RECORDER_B_CONVERT=1, else today's load-then-store, counted where it is shared.
static void AheadCount(std::atomic<u64>& counter) {
    if (Native::LockTime::FreeConvert()) [[unlikely]] {
        counter.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    counter.store(counter.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    Native::LockTime::NoteFreeRead(Native::LockTime::FreeAheadCounters);
}

bool NativeRenderer::AheadCommit(u64 position, u32 size, vk::DescriptorBufferInfo& info) {
    auto& arena = ahead_arena;
    if (!arena.buffer) return false;
    const u64 bytes = Common::AlignUp<u64>(size, AheadArena::Align);
    const u64 capacity = arena.capacity;
    const u64 offset = position & (capacity - 1);
    // The list being recorded binds them: the segments wait for the GPU to run it.
    const u64 tick = r.scheduler.CurrentTick() + 1;
    NoteMark(0, tick);
    const u64 mark = ((position / capacity) << AheadArena::TickBits) |
                     (tick & AheadArena::TickMask);
    const u64 first = offset >> AheadArena::SegmentBits;
    const u64 last = (offset + bytes - 1) >> AheadArena::SegmentBits;
    for (u64 segment = first; segment <= last; ++segment) {
        auto& busy = arena.busy[segment];
        u64 seen = busy.load(std::memory_order_seq_cst);
        while (seen < mark && !busy.compare_exchange_weak(seen, mark, std::memory_order_seq_cst)) {
        }
    }
    // Claims only grow: once the head is a capacity past the position, a later claim may
    // have the same offsets.
    if (arena.head.load(std::memory_order_seq_cst) - position >= capacity) {
        AheadCount(arena.stale); // FEAT-SGT-079 (free2)
        return false;
    }
    info = vk::DescriptorBufferInfo{arena.handle, offset, size};
    AheadCount(arena.bound); // FEAT-SGT-079 (free2)
    return true;
}

static bool LongLivedSetsOn() {
    static const bool on = [] {
        const char* env = std::getenv("SHADGT_LONG_LIVED_SETS");
        // PERF-GTS-407: on unless set to something else
        const bool enabled = (!env || !*env || env[0] == '1') && !UiHires::Enabled();
        if (enabled) Native::DeadHandles::enabled.store(true, std::memory_order_release);
        return enabled;
    }();
    return on;
}

// PERF-GTS-398 (with SHADGT_PARALLEL_RECORDING=1; SHADGT_PARALLEL_LATE_BINDINGS=0: as before): a
// draw recorded by a pass worker has its descriptor sets looked up by that worker. The
// recorder did it for every such draw (PushBindings, 9.6% of its CPU time in a race at Tokyo
// with 87% of the draws recorded by workers), and handed over the sets.
static bool LateBindingsOn() {
    static const bool on = [] {
        const char* env = std::getenv("SHADGT_PARALLEL_LATE_BINDINGS");
        return !(env && env[0] == '0') && ParallelRecordingRequested();
    }();
    return on;
}

// PERF-SGT-020: the recorder's last looked-up buffer sizes. Emptied when handles die: the
// driver may give a new buffer of another size the same handle value.
namespace {
/// FEAT-SGT-022: bumped when handles die, so the binder thread's cache is emptied too.
std::atomic<u64> g_buffer_size_epoch{0};
struct BufferSizeCache {
    std::array<std::pair<u64, u64>, 64> entries{};
    u64 epoch = 0;
    u64 Get(vk::Buffer buffer) {
        if (const u64 now = g_buffer_size_epoch.load(std::memory_order_acquire); now != epoch) {
            entries.fill({});
            epoch = now;
        }
        const u64 handle = u64(VkBuffer(buffer));
        auto& entry = entries[((handle >> 4) ^ (handle >> 11)) & 63];
        if (entry.first != handle) {
            entry = {handle, Native::BufferSizes::Find(handle)};
        }
        return entry.second;
    }
};
thread_local BufferSizeCache t_buffer_sizes;

/// The range a buffer bound with a dynamic offset is written with: the next power of two
/// (256 bytes or more) when the buffer still holds it from `offset`, or the range itself.
u64 BucketRange(vk::Buffer buffer, u64 offset, u64 range) {
    const u64 bucket = std::bit_ceil(std::max<u64>(range, 256));
    if (bucket == range || bucket > (u64{1} << 30)) return range;
    return offset + bucket <= t_buffer_sizes.Get(buffer) ? bucket : range;
}
} // namespace

// FEAT-SGT-079 (free14): a kept set's key holds the handles of the writes it was made from, which
// are the draw's writes now: those are checked as a write would be (recorded only: nothing is
// replayed for a set bound again).
template <class Writes>
void NativeRenderer::CheckKeptSet(const Writes& writes, const char* path) {
    if (!CmdBuf::handle_check.load(std::memory_order_relaxed) || writes.empty()) return;
    HandlePath handle_path{path};
    CmdBuf::CheckWrites(writes.data(), static_cast<u32>(writes.size()), 0);
}

void NativeRenderer::LongSetsUpkeep() {
    Native::OrderedTiming::Scope ordered_timing{Native::OrderedTiming::LongSetsUpkeep}; // DIAG-SGT-023
    if (!LongLivedSetsOn()) return;
    static thread_local std::vector<u64> dead;
    const bool some = Native::DeadHandles::Take(dead);
    if (some) g_buffer_size_epoch.fetch_add(1, std::memory_order_release); // PERF-SGT-020
    if (skip_empty_long_sets_upkeep && !some && !long_sets_over_limit.load(std::memory_order_acquire)) {
        return;
    }
    Native::LockTime::NoteFreeRead(Native::LockTime::FreeLongSetsWork); // FEAT-SGT-079 (free1)
    std::unique_lock<std::mutex> lock{long_sets_mutex, std::defer_lock};
    if (ParallelRecordingRequested() || AnyBinder()) lock.lock(); // FEAT-SGT-022: the binder's too
    Native::LockTime::LeafHold leaf_hold_long{Native::LockTime::LeafLongSets}; // FEAT-SGT-079 (free26)
    if (!lock.owns_lock()) leaf_hold_long.Leave();
    if (some) DropLongSets(dead);
    if (long_sets.entries.Size() > LongSetLimit || long_sets.unused_sets > 20000) FlushLongSets();
    if (skip_empty_long_sets_upkeep) long_sets_over_limit.store(false, std::memory_order_release);
}

bool NativeRenderer::CanBindLate(const Pipeline& pipeline, DrawBindings& b) {
    if (!LateBindingsOn() || !LongLivedSetsOn() || b.writes.empty()) return false;
    if (!b.groups_ready) b.PrepareWriteGroups();
    if (b.key_layout != pipeline.GetLayout()) b.PrepareDescriptorKeys(pipeline);
    u32 offsets = 0;
    bool any = false;
    for (u32 index = 0; index < b.grouped_writes.size(); ++index) {
        if (b.grouped_writes[index].empty() || index == pipeline.PushSet()) continue;
        const u32 dynamic = pipeline.DynamicBuffers(index);
        if (dynamic == 0 || !b.descriptor_keys[index].cacheable || !pipeline.SetLayout(index)) {
            return false; // a set of the list's own cache: the recorder's
        }
        offsets += dynamic;
        any = true;
    }
    return any && offsets <= 128;
}

void NativeRenderer::BindLateThunk(void* owner, void* prepared,
        std::array<vk::DescriptorSet, Shader::Backend::MaxDescriptorSets>& sets,
        std::array<u8, Shader::Backend::MaxDescriptorSets>& counts,
        boost::container::static_vector<u32, 128>& offsets) {
    static_cast<NativeRenderer*>(owner)->BindLate(*static_cast<PreparedDraw*>(prepared), sets,
                                                  counts, offsets);
}

void NativeRenderer::BindLate(PreparedDraw& p,
        std::array<vk::DescriptorSet, Shader::Backend::MaxDescriptorSets>& sets,
        std::array<u8, Shader::Backend::MaxDescriptorSets>& counts,
        boost::container::static_vector<u32, 128>& offsets) {
    HandlePath handle_path{"BindLate (sequencer-side bind)"}; // FEAT-SGT-079 (free13)
    // As PushBindings does for a long-lived set, without the stream: the key without the
    // offsets, the table, and on a miss a set written at once (it is bound right after, and
    // another thread may find it in the table as soon as the lock is given up).
    const Pipeline& pipeline = *p.pipeline;
    DrawBindings& b = p.bindings;
    const vk::Device vk_device = r.instance.GetDevice();
    static thread_local std::vector<u64> key;
    static thread_local std::vector<vk::WriteDescriptorSet> updates;
    static thread_local std::vector<vk::DescriptorBufferInfo> infos;
    static thread_local std::vector<u64> handles;
    const auto fits = [](const vk::DescriptorBufferInfo& info) {
        return info.buffer && info.range != VK_WHOLE_SIZE && info.offset <= 0xFFFFFFFFull;
    };
    for (u32 index = 0; index < b.grouped_writes.size() && index < sets.size(); ++index) {
        const auto& writes = b.grouped_writes[index];
        if (writes.empty() || index == pipeline.PushSet()) continue;
        const u32 dynamic = pipeline.DynamicBuffers(index);
        auto& prepared_key = b.descriptor_keys[index];
        if (dynamic == 0 || offsets.size() + dynamic > offsets.capacity()) continue; // CanBindLate
        prepared_key.RefreshBuffers<false>();
        const auto& words = prepared_key.words;
        const size_t at = offsets.size();
        offsets.resize(at + dynamic, 0u);
        key.assign(words.begin(), words.end());
        for (const auto& entry : prepared_key.buffers) {
            const u64 buffer = words[entry.word];
            const u64 offset = words[entry.word + 1];
            const u64 range = words[entry.word + 2];
            if (entry.slot >= dynamic || buffer == 0 || range == VK_WHOLE_SIZE ||
                offset > 0xFFFFFFFFull) {
                continue;
            }
            offsets[at + entry.slot] = static_cast<u32>(offset);
            key[entry.word + 1] = 0;
        }
        const XXH128_hash_t wide = XXH3_128bits(key.data(), key.size() * sizeof(u64));
        counts[index] = static_cast<u8>(dynamic);
        const vk::DescriptorSetLayout layout = pipeline.SetLayout(index);
        const u64 layout_key = u64(VkDescriptorSetLayout(layout));
        std::scoped_lock lock{long_sets_mutex};
        Native::LockTime::LeafHold leaf_hold_2515{Native::LockTime::LeafLongSets}; // FEAT-SGT-079 (free26)
        if (const auto kept = long_sets.entries.Find(wide.low64, wide.high64)) {
            CheckKeptSet(writes, "a kept long-lived set bound late (BindLate; no write recorded)"); // FEAT-SGT-079 (free14)
            sets[index] = kept;
            ++long_sets.late_hits;
            continue;
        }
        const vk::DescriptorSet set = MakeLongSet(layout);
        if (!set) continue; // as a draw the recorder finds no set for: not bound
        size_t buffer_count = 0;
        for (const auto& write : writes) {
            if (write.pBufferInfo) buffer_count += write.descriptorCount;
        }
        updates.clear();
        infos.clear();
        infos.reserve(buffer_count);
        handles.clear();
        handles.push_back(layout_key);
        for (const auto& write : writes) {
            auto update = write;
            update.dstSet = set;
            if (write.pBufferInfo) {
                const size_t first = infos.size();
                for (u32 n = 0; n < write.descriptorCount; ++n) {
                    auto info = write.pBufferInfo[n];
                    handles.push_back(u64(VkBuffer(info.buffer)));
                    if (write.descriptorType == vk::DescriptorType::eStorageBuffer &&
                        write.dstBinding + n < dynamic && fits(info)) {
                        info.offset = 0;
                    }
                    infos.push_back(info);
                }
                if (write.descriptorType == vk::DescriptorType::eStorageBuffer) {
                    update.descriptorType = vk::DescriptorType::eStorageBufferDynamic;
                }
                update.pBufferInfo = infos.data() + first;
            } else if (write.pImageInfo) {
                for (u32 n = 0; n < write.descriptorCount; ++n) {
                    handles.push_back(u64(VkImageView(write.pImageInfo[n].imageView)));
                    handles.push_back(u64(VkSampler(write.pImageInfo[n].sampler)));
                }
            }
            updates.push_back(update);
        }
        vk_device.updateDescriptorSets(
            vk::ArrayProxy<const vk::WriteDescriptorSet>{static_cast<u32>(updates.size()),
                                                         updates.data()}, {});
        // A handle of the set that died after the draw went into its packet: the recorder
        // has dropped that handle's sets already and would not see this one. It is used for
        // this draw and written again once the GPU ran the draw's list.
        bool died = long_sets.dead_count - p.late_dead_seq > long_sets.dead_ring.size();
        for (u64 n = p.late_dead_seq; !died && n < long_sets.dead_count; ++n) {
            const u64 dead = long_sets.dead_ring[n % long_sets.dead_ring.size()];
            died = std::ranges::find(handles, dead) != handles.end();
        }
        if (died || !StoreLongSet(wide.low64, wide.high64, layout, set, handles)) {
            long_sets.retired.push_back({p.late_retire_tick, layout_key, set});
            ++long_sets.late_not_kept;
        } else {
            ++long_sets.late_made;
        }
        sets[index] = set;
    }
}

vk::DescriptorSet NativeRenderer::MakeLongSet(vk::DescriptorSetLayout layout) {
    const vk::Device vk_device = r.instance.GetDevice();
    // PERF-GTS-376: a set of a dropped entry first (the GPU is done with it).
    const u64 layout_key = u64(VkDescriptorSetLayout(layout));
    if (!long_sets.retired.empty()) {
        const u64 done = r.scheduler.GetWorkSemaphore()->KnownGpuTick();
        while (!long_sets.retired.empty() && MarkFree(long_sets.retired.front().tick, done)) {
            const auto& ready = long_sets.retired.front();
            long_sets.spare[ready.layout].push_back(ready.set);
            long_sets.retired.pop_front();
        }
    }
    if (const auto it = long_sets.spare.find(layout_key);
        it != long_sets.spare.end() && !it->second.empty()) {
        const vk::DescriptorSet set = it->second.back();
        it->second.pop_back();
        ++long_sets.rewritten;
        return set;
    }
    for (u32 attempt = 0; attempt < 2; ++attempt) {
        if (long_sets.pools.empty() || attempt == 1) {
            long_sets.pools.push_back(TakeDescriptorPool());
        }
        const vk::DescriptorSetAllocateInfo alloc{
            .descriptorPool = long_sets.pools.back(),
            .descriptorSetCount = 1,
            .pSetLayouts = &layout,
        };
        vk::DescriptorSet set{};
        if (vk_device.allocateDescriptorSets(&alloc, &set) == vk::Result::eSuccess) {
            return set;
        }
    }
    return {};
}

bool NativeRenderer::AheadRetained(const PreparedDraw& p, size_t info_index,
                                   const vk::DescriptorBufferInfo& info) {
    // FIX-GTS-393: with SHADGT_AHEAD_UPLOAD_MB a prepared draw's constants are bound from the
    // ahead arena (PERF-GTS-377), not from one of the list's upload chunks. Parallel recording
    // only took a buffer info for upload memory when its buffer was one of those chunks, so
    // with the arena on it refused every draw (742,275 of 840,428 in 10 s at Tokyo, all at
    // this check). The arena's bytes hold as a chunk's do: the segments are marked with the
    // tick of the list being recorded, and no thread writes there before the GPU ran it. The
    // mark is made again here, for the list open now (a Splice since the commit opened a new
    // one), and the position is checked against the head as at the commit.
    const auto& arena = ahead_arena;
    if (!arena.buffer || info.buffer != arena.handle || info.range == 0 ||
        info.range == VK_WHOLE_SIZE) {
        return false;
    }
    for (const auto& upload : p.uploads) {
        if (upload.info != info_index || upload.size != info.range || upload.ahead == ~u64{0} ||
            (upload.ahead & (arena.capacity - 1)) != info.offset) {
            continue;
        }
        vk::DescriptorBufferInfo again;
        return AheadCommit(upload.ahead, upload.size, again) && again.offset == info.offset;
    }
    return false;
}

bool NativeRenderer::StoreLongSet(u64 hash, u64 check, vk::DescriptorSetLayout layout,
                                  vk::DescriptorSet set, std::span<const u64> handles) {
    // FIX-GTS-503: a sampler dropped between the draw's lookups and here (its note possibly taken
    // before this set existed) would leave the set kept for good, found again by a new sampler
    // given the same handle value. Used for this draw only, as a set whose handle died.
    if (HoldsDroppedSampler(handles)) {
        return false;
    }
    long_sets.entries.Insert(hash, check, u64(VkDescriptorSetLayout(layout)), set);
    Native::LockTime::NoteOrdered(Native::LockTime::OrdSharedSet); // FEAT-SGT-079 (ordered1)
    if (skip_empty_long_sets_upkeep && long_sets.entries.Size() == LongSetLimit + 1) {
        long_sets_over_limit.store(true, std::memory_order_release);
    }
    // PERF-GTS-378: a list per handle (a multimap walked a handle they all hold at each insert).
    // FIX-SGT-044: the set goes once into each distinct handle's list, and a list is thinned by
    // ids and serials (Native::KeptSetUsers), so a pass always removes more than half of it.
    // The ahead upload arena lives as long as the renderer and is left out.
    long_sets.users.Add(hash, check, handles, u64(VkBuffer(ahead_arena.handle)));
    ++long_sets.made;
    return true;
}

bool NativeRenderer::HoldsDroppedSampler(std::span<const u64> handles) {
    if (SamplersDropped() == 0) {
        return false; // none ever dropped (the usual case: the table far from its budget)
    }
    std::scoped_lock lock{sampler_mutex};
    for (const auto& [tick, sampler] : retired_samplers) {
        const u64 dropped = u64(VkSampler(sampler->Handle()));
        if (std::ranges::find(handles, dropped) != handles.end()) {
            return true;
        }
    }
    return false;
}

void NativeRenderer::DropLongSets(std::span<const u64> dead_handles) {
    for (const u64 handle : dead_handles) {
        long_sets.dead_ring[long_sets.dead_count++ % long_sets.dead_ring.size()] = handle; // PERF-GTS-398
        // The open list may have bound the set: it is written again only after the GPU ran it.
        const u64 tick = r.scheduler.CurrentTick() + 1;
        NoteMark(1, tick);
        const bool had_sets = long_sets.users.Drop(handle, [&](u64 hash, u64 check) {
            vk::DescriptorSet set{};
            u64 layout = 0;
            if (!long_sets.entries.Erase(hash, check, set, layout)) {
                return;
            }
            ++long_sets.dropped;
            // DIAG-SGT-019: by what was destroyed (the sets are empty with the switch off)
            ++stats.miss_diag_drops[stats.miss_diag_views.contains(handle) ? 0
                                    : stats.miss_diag_buffers_seen.contains(handle) ? 1 : 2];
            if (layout == handle) {
                ++long_sets.unused_sets; // its layout goes: no pipeline can use it again
            } else {
                long_sets.retired.push_back({ListMark(tick), layout, set}); // out of the table
            }
        });
        if (had_sets) long_sets.spare.erase(handle); // sets of a layout that goes
    }
}

void NativeRenderer::FlushLongSets() {
    // The open list may bind these sets: the pools are reset once the GPU ran it.
    const u64 tick = r.scheduler.CurrentTick() + 1;
    NoteMark(2, tick);
    {
        std::scoped_lock chunk_lock{chunk_mutex};
        for (const auto pool : long_sets.pools) {
            retiring_pools.emplace_back(tick, pool);
        }
    }
    long_sets.pools.clear();
    long_sets.entries.Clear();
    long_sets.users.Clear();
    long_sets.retired.clear();
    long_sets.spare.clear();
    long_sets.unused_sets = 0;
    ++long_sets.flushes;
}

static int RecorderBinderWanted() {
    // FEAT-SGT-022: PushBindings on a thread of its own, on by default (GT7 at Alsace: 55.0 to
    // 57.2 fps); SHADGT_RECORDER_BINDER=0 off, =2 a drain after every job. Not with parallel
    // recording (its captures and pending updates are the recorder's) nor with the descriptor
    // diagnostics, whose counters the recorder reports.
    static const int wanted = [] {
        const char* env = std::getenv("SHADGT_RECORDER_BINDER");
        const bool asked = env && *env;
        const int mode = !asked ? 1 : env[0] == '1' || env[0] == '2' ? env[0] - '0' : 0;
        if (mode == 0) return 0;
        const char* reuse_diag = std::getenv("SHADGT_DIAG_DESCRIPTOR_REUSE");
        if (ParallelRecordingRequested() || DescriptorAllocDiagEnabled() ||
            (reuse_diag && reuse_diag[0] == '1')) {
            if (asked) {
                LOG_WARNING(Render_Vulkan, "FEAT-SGT-022: SHADGT_RECORDER_BINDER is ignored with "
                                           "parallel recording or the descriptor diagnostics");
            }
            return 0;
        }
        return mode;
    }();
    return wanted;
}

NativeRenderer::DrawBindings& NativeRenderer::NextBindings() {
    RecordContext& c = Ctx();
    auto* const binder = CtxBinder(); // FEAT-SGT-079: this context's
    if (!binder) {
        return c.binding_slots[0];
    }
    const u32 slot = c.binding_next++ % RecordContext::BindingSlots;
    namespace OT = Native::OrderedTiming;
    const u64 from = OT::Enabled() ? OT::Ticks() : 0;
    binder->WaitDone(c.binding_jobs[slot]);
    if (OT::Enabled()) OT::NoteBinder(OT::BinderWaitTicks, OT::Ticks() - from);
    return c.binding_slots[slot];
}

NativeRenderer::BindInputs NativeRenderer::TakeBindInputs(Stream& s, const DrawBindings& b) {
    BindInputs inputs;
    inputs.generation = registry->Generation() + unmap_generation.load(std::memory_order_acquire) +
                        buffer_generation + UnmarkedReleases() + // FEAT-SGT-079 (free47)
                        SamplersDropped(); // FIX-GTS-503
    inputs.pipeline_epoch = s.pipelines.InvalidationEpoch();
    inputs.invalidate = std::exchange(s.binding_commands_stale, false);
    inputs.push = b.push;
    return inputs;
}

void NativeRenderer::RunBindJob(void* owner, BindJob& job, CommandRing&) {
    // PERF-SGT-335 (diagnostics builds only): the binder times the binds of the draws the
    // recorder times. Its own flag was never set and stayed on, so every bind read the thread's
    // CPU time and the clock at each of its nine phases while the recorder and the command
    // thread waited for it: GT7's menus ran at 31 frames a second, 56 with the sample followed.
    NATIVE_DIAGNOSTIC(t_timed = job.inputs.timed);
    static_cast<NativeRenderer*>(owner)->PushBindingsWith(*job.pipeline, job.bind_point,
                                                          *job.bindings, *job.stream, job.cmd,
                                                          job.inputs);
}

void NativeRenderer::PushBindings(const Pipeline& pipeline, vk::PipelineBindPoint bind_point,
                                  DrawBindings& b) {
    LongSetsUpkeep();
    Stream& s = Ctx().stream;
    RecordContext& c = Ctx();
    const u8 binder_index = ContextIndex();
    auto& binder = binders[binder_index]; // FEAT-SGT-079: this context's
    if (!binder && RecorderBinderWanted() != 0 && s.cmd.Ring()) {
        binder = std::make_unique<Native::RecorderBinder<BindJob>>(this, &RunBindJob);
        binder_mode = RecorderBinderWanted();
        LOG_WARNING(Render_Vulkan, "FEAT-SGT-022: descriptor binds are made on a binder thread{}",
                    binder_mode == 2 ? ", one at a time (SHADGT_RECORDER_BINDER=2)" : "");
    }
    namespace OT = Native::OrderedTiming;
    // FEAT-SGT-022: the binds of a draw whose bindings sit in a slot go to the binder; the
    // command thread replays them where this placeholder is. Others (prepared draws, parallel
    // captures) are made here, after the binder's.
    const bool in_slot = &b >= c.binding_slots.data() &&
                         &b < c.binding_slots.data() + c.binding_slots.size();
    // A prepared draw's bindings live in it, kept until its jobs have run (FreePrepared).
    PreparedDraw* const binding_prepared = Ctx().binding_prepared; // FEAT-SGT-079
    const bool in_prepared = binding_prepared && &b == &binding_prepared->bindings;
    if (binder && (in_slot || in_prepared) && !parallel_binding_capture && s.cmd.Ring()) {
        const u64 from = OT::Enabled() ? OT::Ticks() : 0;
        BindJob& job = binder->Next();
        if (OT::Enabled()) OT::NoteBinder(OT::BinderWaitTicks, OT::Ticks() - from);
        job.pipeline = &pipeline;
        job.bind_point = bind_point;
        job.bindings = &b;
        job.stream = &s;
        job.cmd = s.cmd.OnRing(&binder->Ring());
        job.inputs = TakeBindInputs(s, b);
        job.inputs.on_binder = true;
        NATIVE_DIAGNOSTIC(job.inputs.timed = t_timed); // PERF-SGT-335
        const u64 seq = binder->Push();
        if (in_slot) {
            c.binding_jobs[&b - c.binding_slots.data()] = seq;
        } else {
            binding_prepared->binder_job = seq;
            binding_prepared->binder_index = binder_index;
        }
        auto* const owner = binder.get();
        s.cmd.Control([owner, seq](Scheduler& scheduler) {
            owner->WaitDone(seq);
            // FEAT-SGT-079 (free23): a placeholder reached after a later job's of this binder finds its
            // commands replayed already (with that job's); replaying from there would move the ring's
            // replayed mark back and run spent commands again. Skipped and counted (must be 0).
            const u64 start = owner->Ring().Replayed(), end = owner->End(seq);
            if (end >= start) {
                scheduler.ReplayFrom(owner->Ring(), start, end);
                owner->Replayed(seq);
            } else {
                Native::LockTime::Count(Native::LockTime::g_free_phase.binder_late);
            }
        });
        OT::NoteBinder(OT::BinderJobs);
        if (binder_mode == 2) DrainBinder();
        return;
    }
    if (binder) {
        DrainBinder();
        OT::NoteBinder(OT::BinderInline);
    }
    PushBindingsWith(pipeline, bind_point, b, s, s.cmd, TakeBindInputs(s, b));
}

namespace {
// FEAT-SGT-079 (ordered1, SHADGT_RECORDER_B_LOCKTIME=1; counting only): each set's resolved slots
// (buffer, offset, range / sampler, view, layout, from the set's descriptor key) against the same
// set of the previous push on this thread (a recorder, or the binder thread that pushes for it),
// graphics and compute apart.
struct RepeatPush {
    bool on = false, timed = false, all_same = true;
    u32 sets = 0;
    u64 ticks = 0;
    ~RepeatPush() {
        if (!on) return;
        namespace L = Native::LockTime;
        if (sets != 0) {
            L::NoteRepeat(L::RepPushAll, 1);
            if (all_same) L::NoteRepeat(L::RepPushSame, 1);
        }
        if (timed) {
            L::NoteRepeat(L::RepTimed, 1);
            L::NoteRepeat(L::RepTicks, ticks);
        }
    }
};
thread_local std::array<std::array<std::vector<u64>, Shader::Backend::MaxDescriptorSets>, 2> t_repeat_last;
template <typename Key, typename Writes>
void RepeatSet(RepeatPush& rp, bool compute, u32 index, const Key& key, const Writes& writes) {
    namespace L = Native::LockTime;
    const u64 from = rp.timed ? L::Ticks() : 0;
    if (index >= t_repeat_last[0].size()) return;
    auto& last = t_repeat_last[compute][index];
    ++rp.sets;
    if (!key.cacheable) {
        L::NoteRepeat(L::RepSetNoKey, 1);
        rp.all_same = false;
        last.clear();
    } else {
        const auto& w = key.words;
        // Word 0 is the set layout: a set of another layout compares as all different.
        const bool comparable = last.size() == w.size() && !w.empty() && last[0] == w[0];
        u64 buf_same = 0, buf_all = 0, img_same = 0, img_all = 0;
        size_t next = 1;
        for (const auto& write : writes) {
            next += 4;
            for (u32 n = 0; n < write.descriptorCount && next + 2 < w.size(); ++n, next += 3) {
                const bool same = comparable && w[next] == last[next] && w[next + 1] == last[next + 1] &&
                                  w[next + 2] == last[next + 2];
                if (write.pBufferInfo) {
                    ++buf_all;
                    buf_same += same;
                } else {
                    ++img_all;
                    img_same += same;
                }
            }
        }
        const bool set_same = comparable && std::equal(w.begin(), w.end(), last.begin());
        L::NoteRepeat(L::RepBufSame, buf_same);
        L::NoteRepeat(L::RepBufAll, buf_all);
        L::NoteRepeat(L::RepImgSame, img_same);
        L::NoteRepeat(L::RepImgAll, img_all);
        L::NoteRepeat(L::RepSetAll, 1);
        if (set_same) L::NoteRepeat(L::RepSetSame, 1);
        else rp.all_same = false;
        last.assign(w.begin(), w.end());
    }
    if (from != 0) rp.ticks += L::Ticks() - from;
}
} // namespace
void NativeRenderer::PushBindingsWith(const Pipeline& pipeline, vk::PipelineBindPoint bind_point,
                                      DrawBindings& b, Stream& s, const CmdBuf& cmdbuf,
                                      const BindInputs& inputs) {
    HandlePath handle_path{"PushBindingsWith (pushed or long-lived set)"}; // FEAT-SGT-079 (free13)
    // PERF-GTS-375 (SHADGT_LONG_LIVED_SETS=1, with SHADGT_DYNAMIC_BUFFER_OFFSETS=1): sets with
    // dynamic offsets are kept across lists. A list has about 40 draws, so its own cache reused
    // 18% of them; 93% match a set of the last 10 s (DIAG-GTS-373).
    static const bool long_sets_on = LongLivedSetsOn();
    // PERF-GTS-398: with parallel recording the table is the pass workers' too.
    static const bool long_sets_shared = ParallelRecordingRequested();
    // FEAT-SGT-022: and the binder's (locked as it is shared, without changing what is kept).
    const bool long_sets_locked = long_sets_shared || AnyBinder();
    auto* pending_owner = inputs.on_binder ? nullptr : FindParallelRuntime(this);
    if(!parallel_binding_capture && pending_owner)
        pending_owner->descriptor_updates.Flush(r.instance.GetDevice(),PendingDescriptorUpdates::Serial);
    Native::SlowCallTrace<9> trace{t_timed, "descriptor-bindings",
        {"push-constants", "groups-keys", "push-descriptor", "hash-lookup", "allocate",
         "copy-writes", "update-descriptors", "store-key", "bind-set"}};
    if (bind_point == vk::PipelineBindPoint::eGraphics && !inputs.on_binder) {
        trace.AccumulateInto(stats.bind_phase_ns, stats.bind_phase_calls); // DIAG-GTS-372
    }
    static const bool reuse_enabled = [] {
        const char* env = std::getenv("SHADGT_NATIVE_REUSE");
        return !(env && env[0] == '0');
    }();
    const bool reuse = reuse_enabled && !parallel_binding_capture;
    if (inputs.invalidate) {
        s.binding_commands.Invalidate(); // FIX-GTS-420, in the order the binds were asked for
    }
    if (reuse) {
        s.binding_commands.Prepare(pipeline.GetLayout(), u32(bind_point), inputs.generation,
                                   inputs.pipeline_epoch);
    }
    const auto stage_flags =
        pipeline.IsCompute() ? vk::ShaderStageFlagBits::eCompute : AllGraphicsStageBits;
    if (!parallel_binding_capture && (!reuse || !s.binding_commands.SamePush(inputs.push))) {
        cmdbuf.pushConstants(pipeline.GetLayout(), stage_flags, 0u, sizeof(inputs.push),
                             &inputs.push);
        if (reuse) s.binding_commands.NotePush(inputs.push);
    }
    if (b.writes.empty()) {
        return;
    }
    // SHD-002: each stage's writes go to its own set; one set may be pushed.
    trace.Next(1);
    if (!b.groups_ready) b.PrepareWriteGroups();
    const auto& by_set = b.grouped_writes;
    const bool built_here = b.key_layout != pipeline.GetLayout();
    if (built_here) b.PrepareDescriptorKeys(pipeline);
    const vk::Device vk_device = r.instance.GetDevice();
    static thread_local boost::container::small_vector<vk::WriteDescriptorSet, 64> updates;
    updates.clear();
    std::array<vk::DescriptorSet, Shader::Backend::MaxDescriptorSets> sets{};
    // PERF-GTS-374: a dynamic set's offsets (by binding), the infos its new set is written
    // with (offset 0) and its key without the offsets.
    static thread_local std::array<boost::container::static_vector<u32, 96>,
                                   Shader::Backend::MaxDescriptorSets> dynamic_offsets;
    static thread_local std::vector<vk::DescriptorBufferInfo> dynamic_infos;
    static thread_local std::vector<u64> dynamic_key;
    for (auto& offsets : dynamic_offsets) {
        if (!offsets.empty()) offsets.clear();
    }
    dynamic_infos.clear();
    dynamic_infos.reserve(512);
    const auto dynamic_offset_fits = [](const vk::DescriptorBufferInfo& info) {
        return info.buffer && info.range != VK_WHOLE_SIZE && info.offset <= 0xFFFFFFFFull;
    };
    PendingDescriptorUpdates* pending=parallel_binding_capture && pending_owner ? &pending_owner->descriptor_updates : nullptr;
    bool deferred=false;u64 staged_before=0;
    if(pending) {
        const auto check=[&] {
            const auto buffers=std::span<const vk::DescriptorBufferInfo>{b.buffers.data(),b.buffers.size()};
            const auto images=std::span<const vk::DescriptorImageInfo>{b.images.data(),b.images.size()};
            if(parallel_binding_capture->counts_proven)
                return pending->CheckCounts(parallel_binding_capture->ordinary_writes,parallel_binding_capture->ordinary_buffers,parallel_binding_capture->ordinary_images);
            return parallel_binding_capture->write_structure_proven
                ? pending->Check<true>(by_set,pipeline.PushSet(),buffers,images)
                : pending->Check(by_set,pipeline.PushSet(),buffers,images);
        };
        auto admission=check();
        if(admission==PendingDescriptorUpdates::Admission::Capacity) {
            NATIVE_DIAGNOSTIC(++pending->overflow_draws);
            pending->Flush(vk_device,PendingDescriptorUpdates::Capacity);
            admission=check(); // revalidate all rows; capacity may have stopped the first scan
        }
        deferred=admission==PendingDescriptorUpdates::Admission::Yes;
        if(!deferred) {
            const bool overflow=admission==PendingDescriptorUpdates::Admission::Capacity;
            if(!overflow)NATIVE_DIAGNOSTIC(++pending->unsupported_draws);
            pending->Flush(vk_device,overflow?PendingDescriptorUpdates::Capacity:PendingDescriptorUpdates::Unsupported);
        }
        staged_before=pending->staged_rows;
    }
    const bool alloc_diag = DescriptorAllocDiagEnabled();
    const unsigned alloc_kind = pipeline.IsCompute() ? 1 : 0;
    u32 alloc_misses = 0;
    if (alloc_diag && descriptor_alloc_owner != this) { descriptor_alloc_metrics = {}; std::fill_n(descriptor_bind_sets, 2, 0); std::fill_n(descriptor_bind_runs, 2, 0); std::fill_n(descriptor_bind_multi, 2, 0); descriptor_alloc_owner = this; }
    RepeatPush repeat_push; // FEAT-SGT-079 (ordered1)
    if (Native::LockTime::Timed()) { // FEAT-SGT-079 (views1): on the binder thread too (in no job there)
        repeat_push.on = true;
        repeat_push.timed = (++Native::LockTime::t_state.repeat_seq & 63) == 0;
    }
    try { for (u32 index = 0; index < by_set.size(); ++index) {
        auto& writes = by_set[index];
        if (writes.empty()) {
            continue;
        }
        if (index == pipeline.PushSet()) {
            continue; // recorded in the original set order after host updates
        }
        const vk::DescriptorSetLayout layout = pipeline.SetLayout(index);
        trace.Next(3, index, writes.size());
        // Cache values, never pointers into per-draw binding storage. Rebind even
        // on a hit so pipeline-layout switches and intervening passes remain safe.
        auto& prepared_key = b.descriptor_keys[index];
        // Preparation hashed the complete key. Commit changes only buffer slots;
        // recompute the same XXH3 hash only when those values actually changed.
        const bool key_changed = (!built_here || parallel_binding_capture || !SkipRedundantDescriptorWork()) &&
                                 prepared_key.RefreshBuffers<false>();
        const auto& key = prepared_key.words;
        const bool cacheable = prepared_key.cacheable;
        std::span<const u64> descriptor_key{key.data(), key.size()};
        if (repeat_push.on) RepeatSet(repeat_push, bind_point == vk::PipelineBindPoint::eCompute, index, prepared_key, writes); // FEAT-SGT-079 (ordered1)
        const u32 dynamic_buffers = pipeline.DynamicBuffers(index);
        u64 key_check = 0; // PERF-GTS-376: the other half of a dynamic set's 128-bit hash
        if (dynamic_buffers != 0) {
            // hashed below, without the offsets
        } else if (cacheable && (key_changed || (SkipRedundantDescriptorWork() && prepared_key.hash == 0))) {
            prepared_key.hash = Native::Parallel::AdaptiveXXH3(key.data(), key.size() * sizeof(u64));
            NATIVE_DIAGNOSTIC(++descriptor_hash_refreshed);
        } else if (cacheable) {
            NATIVE_DIAGNOSTIC(++descriptor_hash_reused);
        }
        u64 key_hash = cacheable ? prepared_key.hash : 0;
        // PERF-SGT-020 (SHADGT_DYNAMIC_RANGE_BUCKETS=0: as before): a kept set's key held each
        // buffer's exact range, and GT7's draws bind constant blocks of many sizes (about
        // 11,000 different ranges in a race). With 13,600 views and 144 buffers that made
        // 4 million different keys: 30% of a race's sets were new ones, made and written at
        // 19,000 a second, and the table was emptied every 20 s at its 200,000 limit
        // (DIAG-SGT-019). The range is rounded up to a power of two when the buffer still
        // holds it from this draw's offset, in the key and in the written set.
        static const bool range_buckets_on = [] {
            const char* env = std::getenv("SHADGT_DYNAMIC_RANGE_BUCKETS");
            return !(env && env[0] == '0');
        }();
        const bool bucket_ranges = range_buckets_on && long_sets_on && !long_sets_shared &&
                                   !pending && cacheable && dynamic_buffers != 0;
        if (dynamic_buffers != 0) {
            // PERF-GTS-374: the offsets go to the bind; the set is looked up without them.
            auto& offsets = dynamic_offsets[index];
            offsets.assign(dynamic_buffers, 0u);
            if (cacheable) dynamic_key.assign(key.begin(), key.end());
            size_t patch = 0;
            // PERF-GTS-391: a cacheable key lists every buffer info of the set in order, with
            // its binding, and RefreshBuffers has just made its words equal to the infos: the
            // offsets are taken from the key, without going over the writes and their infos
            // again (that loop was 1.6% of the recorder's CPU time in a race at Tokyo, at
            // 110,000 sets a second). The offsets and the key are the same as from the loop.
            if (cacheable) {
                for (const auto& entry : prepared_key.buffers) {
                    const u64 buffer = key[entry.word];
                    const u64 offset = key[entry.word + 1];
                    const u64 range = key[entry.word + 2];
                    if (entry.slot >= dynamic_buffers || buffer == 0 || range == VK_WHOLE_SIZE ||
                        offset > 0xFFFFFFFFull) {
                        continue;
                    }
                    offsets[entry.slot] = static_cast<u32>(offset);
                    dynamic_key[entry.word + 1] = 0;
                    if (bucket_ranges) {
                        dynamic_key[entry.word + 2] = BucketRange(
                            vk::Buffer{reinterpret_cast<VkBuffer>(buffer)},
                            offset, range);
                    }
                }
            } else
            for (const auto& write : writes) {
                if (!write.pBufferInfo) continue;
                for (u32 n = 0; n < write.descriptorCount; ++n, ++patch) {
                    const auto& info = write.pBufferInfo[n];
                    const u32 slot = write.dstBinding + n;
                    if (slot >= dynamic_buffers || !dynamic_offset_fits(info)) continue;
                    offsets[slot] = static_cast<u32>(info.offset);
                    if (cacheable && patch < prepared_key.buffers.size()) {
                        dynamic_key[prepared_key.buffers[patch].word + 1] = 0;
                    }
                }
            }
            if (cacheable) {
                descriptor_key = std::span<const u64>{dynamic_key.data(), dynamic_key.size()};
                const XXH128_hash_t wide =
                    XXH3_128bits(dynamic_key.data(), dynamic_key.size() * sizeof(u64));
                key_hash = wide.low64;
                key_check = wide.high64;
            }
        }
        // DIAG-GTS-373 (SHADGT_DIAG_DESCRIPTOR_REUSE=1): what dynamic buffer offsets would buy.
        // Counts only; nothing recorded changes.
        static const bool reuse_diag = [] {
            const char* env = std::getenv("SHADGT_DIAG_DESCRIPTOR_REUSE");
            return env && env[0] == '1';
        }();
        if (reuse_diag && cacheable && bind_point == vk::PipelineBindPoint::eGraphics) {
            static thread_local std::vector<u64> without_offsets;
            without_offsets.assign(key.begin(), key.end());
            for (const auto& patch : prepared_key.buffers) {
                without_offsets[patch.word + 1] = 0;
            }
            const u64 loose = Native::Parallel::AdaptiveXXH3(
                without_offsets.data(), without_offsets.size() * sizeof(u64));
            if (stats.reuse_diag_serial != s.serial) {
                stats.reuse_diag_serial = s.serial;
                stats.reuse_diag_in_list.clear();
            }
            if (stats.reuse_diag_frame_number != frame) {
                stats.reuse_diag_frame_number = frame;
                stats.reuse_diag_in_frame.clear();
            }
            ++stats.reuse_diag_sets;
            stats.reuse_diag_list += !stats.reuse_diag_in_list.insert(loose).second;
            stats.reuse_diag_frame += !stats.reuse_diag_in_frame.insert(loose).second;
            stats.reuse_diag_window += !stats.reuse_diag_in_window.insert(loose).second;
            stats.reuse_diag_exact += bool(s.descriptor_sets.Find(key_hash, descriptor_key));
        }
        // DIAG-SGT-019 (same switch): how each graphics set's lookup goes, and for a kept set
        // that is not found: whether the same key was made before, whether it names a view,
        // buffer or range never seen in a key, and which kinds of key words differ from the
        // nearest recent new key of the same layout. Counts only.
        if (reuse_diag && bind_point == vk::PipelineBindPoint::eGraphics && !long_sets_shared) {
            if (!cacheable) {
                ++stats.miss_diag_counts[0];
            } else if (dynamic_buffers == 0 || !long_sets_on) {
                ++stats.miss_diag_counts[1];
            } else if (long_sets.entries.Find(key_hash, key_check)) {
                ++stats.miss_diag_counts[2];
            } else {
                ++stats.miss_diag_counts[3];
                stats.miss_diag_remade += !stats.miss_diag_keys.insert(key_hash).second;
                static thread_local std::vector<u8> kinds;
                kinds.assign(descriptor_key.size(), u8{3});
                {
                    size_t next = 1;
                    for (const auto& write : writes) {
                        next += 4;
                        for (u32 n = 0; n < write.descriptorCount && next + 2 < kinds.size();
                             ++n, next += 3) {
                            const u8 first = write.pBufferInfo ? 0 : 4;
                            kinds[next] = first;
                            kinds[next + 1] = first + 1;
                            kinds[next + 2] = first + 2;
                        }
                    }
                }
                bool new_view = false, new_buffer = false, new_range = false;
                for (size_t w = 0; w < kinds.size(); ++w) {
                    const u64 value = descriptor_key[w];
                    if (kinds[w] == 5 && value) {
                        new_view |= stats.miss_diag_views.insert(value).second;
                    } else if (kinds[w] == 0 && value) {
                        new_buffer |= stats.miss_diag_buffers_seen.insert(value).second;
                    } else if (kinds[w] == 2) {
                        new_range |= stats.miss_diag_ranges.insert(value).second;
                    }
                }
                stats.miss_diag_new_view_sets += new_view;
                stats.miss_diag_new_buffer_sets += new_buffer;
                stats.miss_diag_new_range_sets += new_range;
                auto& recent = stats.miss_diag_recent[u64(VkDescriptorSetLayout(layout))];
                size_t best = ~size_t{0};
                const std::vector<u64>* nearest = nullptr;
                u32 best_kinds = 0;
                for (const auto& old : recent.keys) {
                    if (old.size() != descriptor_key.size()) continue;
                    size_t differ = 0;
                    u32 mask = 0;
                    for (size_t w = 0; w < old.size(); ++w) {
                        if (old[w] == descriptor_key[w]) continue;
                        ++differ;
                        mask |= 1u << kinds[w];
                    }
                    if (differ < best) {
                        best = differ;
                        best_kinds = mask;
                        nearest = &old;
                    }
                }
                if (!nearest) {
                    ++stats.miss_diag_first;
                } else {
                    ++stats.miss_diag_by_kinds[best_kinds];
                    stats.miss_diag_words += best;
                    {
                        std::scoped_lock names_lock{views_mutex};
                        Native::LockTime::LeafHold leaf_hold_3208{Native::LockTime::LeafViews}; // FEAT-SGT-079 (free26)
                        for (size_t w = 0; w < kinds.size(); ++w) {
                            if (kinds[w] != 5 || (*nearest)[w] == descriptor_key[w]) continue;
                            const auto name = stats.miss_diag_view_names.find(descriptor_key[w]);
                            ++stats.miss_diag_view_misses[name == stats.miss_diag_view_names.end()
                                                              ? std::string{"unnamed"}
                                                              : name->second];
                        }
                    }
                    if ((best_kinds & 4) && stats.miss_diag_sampled < 12 &&
                        (stats.miss_diag_counts[3] & 0x3ff) == 1) {
                        ++stats.miss_diag_sampled;
                        for (size_t w = 2; w < kinds.size(); ++w) {
                            if (kinds[w] != 2 || (*nearest)[w] == descriptor_key[w]) continue;
                            stats.miss_diag_samples += fmt::format(
                                " [{} words, word {}: range {:#x} was {:#x}, offset {:#x}, "
                                "buffer {:#x} was {:#x}]",
                                kinds.size(), w, descriptor_key[w], (*nearest)[w], key[w - 1],
                                descriptor_key[w - 2], (*nearest)[w - 2]);
                        }
                    }
                }
                if (recent.keys.size() < 64) {
                    recent.keys.emplace_back(descriptor_key.begin(), descriptor_key.end());
                } else {
                    recent.keys[recent.next++ % 64].assign(descriptor_key.begin(),
                                                           descriptor_key.end());
                }
            }
        }
        // PERF-GTS-396: for a draw captured for a parallel pass too. They were left out, so
        // every draw a worker recorded had its sets made and written anew by the recorder (25
        // descriptor rows a draw, 55,000 to 93,000 sets reused in 10 s at Tokyo where the
        // serial recorder reuses a million): 11.5 us a draw for 5.6. The worker binds a kept
        // set with its offsets as the recorder does (FIX-GTS-394); a new one's rows are
        // staged and written before the pass is handed over, and before any serial draw.
        bool long_lived = long_sets_on && dynamic_buffers != 0 && cacheable;
        // PERF-GTS-398: held from the lookup until the new set is in the table.
        std::unique_lock<std::mutex> long_lock{long_sets_mutex, std::defer_lock};
        Native::LockTime::LeafHold leaf_hold_long{Native::LockTime::LeafLongSets}; // FEAT-SGT-079 (free26)
        leaf_hold_long.Leave(); // entered where it locks
        if (long_lived) {
            if (long_sets_locked) long_lock.lock(), leaf_hold_long.Enter();
            else Native::LockTime::NoteFreeRead(Native::LockTime::FreeLongSetsUnlocked); // FEAT-SGT-079 (free1)
            if (const auto kept = long_sets.entries.Find(key_hash, key_check)) {
                CheckKeptSet(writes, "a kept long-lived set bound (found by its key; no write recorded)"); // FEAT-SGT-079 (free14)
                sets[index] = kept;
                ++long_sets.hits;
                NATIVE_DIAGNOSTIC(++stats.descriptor_reuses);
                continue;
            }
        }
        if (cacheable && !long_lived) {
            if (const auto reused = s.descriptor_sets.Find(key_hash, descriptor_key)) {
                CheckKeptSet(writes, "a list's cached set bound again (found by its key; no write recorded)"); // FEAT-SGT-079 (free14)
                sets[index] = reused;
                NATIVE_DIAGNOSTIC(++stats.descriptor_reuses);
                if (alloc_diag) ++descriptor_alloc_metrics.cache_hits[alloc_kind];
                continue;
            }
        }
        trace.Next(4);
        const u64 layout_key = u64(VkDescriptorSetLayout(layout));
        vk::DescriptorSet set{};
        if(parallel_binding_capture && parallel_binding_capture->ahead && !long_lived) {
            auto* ahead=parallel_binding_capture->ahead;
            if(ahead->pipeline_layout==pipeline.GetLayout() && ahead->layouts[index]==layout && ahead->sets[index]) {
                set=ahead->sets[index];++ahead->used_sets;ahead->context->used_sets.fetch_add(1,std::memory_order_relaxed);parallel_binding_capture->ahead_used=true;
            }
        }
        const bool ahead_hit=bool(set);
        if (long_lived) {
            set = MakeLongSet(layout);
            if (!set) long_lived = false; // as before, from the list's pools
        }
        if(!set)set=s.descriptor_reserve.Take(layout_key);
        const bool reserve_hit=bool(set) && !ahead_hit;
        if(reserve_hit)NATIVE_DIAGNOSTIC(++stats.descriptor_reserve_hits);
        if (alloc_diag) { if (reserve_hit) ++descriptor_alloc_metrics.reserve_hits[alloc_kind]; else if(!set) ++alloc_misses; }
        if(!set) {
        std::array<vk::DescriptorSetLayout, 32> layouts;
        layouts.fill(layout);
        std::array<vk::DescriptorSet, 32> allocated{};
        u32 allocate_count = u32(s.descriptor_reserve.BatchSize(layout_key));
        for (u32 attempt = 0; attempt < 3 && !set; ++attempt) {
            if (s.pools.empty() || attempt == 2) {
                if (alloc_diag) { if (s.pools.empty()) ++descriptor_alloc_metrics.pool_initial; else ++descriptor_alloc_metrics.pool_rotate; }
                s.pools.push_back(TakeDescriptorPool());
            }
            // A block may not fit: try one in the same pool, then one in a new pool.
            if (attempt != 0) allocate_count = 1;
            const vk::DescriptorSetAllocateInfo alloc{
                .descriptorPool = s.pools.back(),
                .descriptorSetCount = allocate_count,
                .pSetLayouts = layouts.data(),
            };
            NATIVE_DIAGNOSTIC(++stats.descriptor_allocate_calls);
#if !defined(NDEBUG)
            const bool sampled = alloc_diag && descriptor_alloc_metrics.NextSample();
            u64 cpu_before=0, cpu_after=0;
            const bool cpu_started = sampled && DescriptorThreadCpu100ns(cpu_before);
            const auto wall_start = sampled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
#endif
            const auto allocation_result = vk_device.allocateDescriptorSets(&alloc, allocated.data());
#if !defined(NDEBUG)
            if (alloc_diag) {
                u64 wall_ns=0; bool cpu_valid=false;
                if (sampled) {
                    wall_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-wall_start).count();
                    cpu_valid=cpu_started && DescriptorThreadCpu100ns(cpu_after) && cpu_after >= cpu_before;
                }
                const auto result = allocation_result == vk::Result::eSuccess ? Native::DescriptorResult::Success :
                    (allocation_result == vk::Result::eErrorOutOfPoolMemory || allocation_result == vk::Result::eErrorFragmentedPool)
                        ? Native::DescriptorResult::Capacity : Native::DescriptorResult::Other;
                descriptor_alloc_metrics.Attempt(allocate_count > 1, attempt, result, sampled, wall_ns, cpu_valid, cpu_valid ? cpu_after-cpu_before : 0);
            }
#endif
            if (allocation_result == vk::Result::eSuccess) {
                set = allocated[0];
                NATIVE_DIAGNOSTIC(stats.descriptor_allocations += allocate_count);
                if (allocate_count > 1) s.descriptor_reserve.Store(layout_key,
                    std::span<const vk::DescriptorSet>{allocated.data() + 1, allocate_count - 1});
            }
        }
        }
        if (!set) {
            static std::atomic<u32> logged{};
            if (Sample(logged)) {
                LOG_ERROR(Render_Vulkan, "NAT-100: no descriptor set for a draw");
            }
            continue;
        }
        // A miss needs mutable destinations. Hits and push sets borrow the original
        // writes directly; never leave a destination handle in per-draw storage.
        trace.Next(5);
        // PERF-GTS-398: a set a worker may find in the table is written before it is put
        // there, not staged or batched (a worker would bind it unwritten).
        const bool write_now = long_lived && long_sets_shared;
        if(deferred && !write_now) {
            pending->Stage(writes,set);
            // FIX-GTS-394: the staged rows too are written as dynamic buffers at offset 0 (as
            // the rows below are). They were staged as plain storage buffers at their offsets,
            // into a set whose layout has dynamic ones (SHADGT_DYNAMIC_BUFFER_OFFSETS=1).
            if(dynamic_buffers!=0)for(size_t u=pending->nw-writes.size();u<pending->nw;++u) {
                auto& row=pending->writes[u];
                if(!row.pBufferInfo || row.descriptorType!=vk::DescriptorType::eStorageBuffer)continue;
                row.descriptorType=vk::DescriptorType::eStorageBufferDynamic;
                auto* const infos=pending->buffers.data()+(row.pBufferInfo-pending->buffers.data()); // Stage's copies
                for(u32 n=0;n<row.descriptorCount;++n)
                    if(row.dstBinding+n<dynamic_buffers && dynamic_offset_fits(infos[n]))infos[n].offset=0;
            }
        }
        else Native::AppendDescriptorUpdates(writes,set,updates);
        if (dynamic_buffers != 0 && (!deferred || write_now)) {
            // PERF-GTS-374: written as dynamic buffers at offset 0 (the bind gives the offset).
            for (size_t u = updates.size() - writes.size(); u < updates.size(); ++u) {
                auto& update = updates[u];
                if (!update.pBufferInfo ||
                    update.descriptorType != vk::DescriptorType::eStorageBuffer) {
                    continue;
                }
                update.descriptorType = vk::DescriptorType::eStorageBufferDynamic;
                const size_t first = dynamic_infos.size();
                ASSERT_MSG(first + update.descriptorCount <= dynamic_infos.capacity(),
                           "PERF-GTS-374: more buffer writes than reserved");
                for (u32 n = 0; n < update.descriptorCount; ++n) {
                    auto info = update.pBufferInfo[n];
                    if (update.dstBinding + n < dynamic_buffers && dynamic_offset_fits(info)) {
                        if (bucket_ranges) { // PERF-SGT-020: as in the key
                            info.range = BucketRange(info.buffer, info.offset, info.range);
                        }
                        info.offset = 0;
                    }
                    dynamic_infos.push_back(info);
                }
                update.pBufferInfo = dynamic_infos.data() + first;
            }
        }
        if (write_now) {
            const size_t rows = writes.size();
            vk_device.updateDescriptorSets(
                vk::ArrayProxy<const vk::WriteDescriptorSet>{static_cast<u32>(rows),
                                                             updates.data() + (updates.size() - rows)}, {});
            updates.resize(updates.size() - rows);
        }
        trace.Next(7);
        if (long_lived) {
            static thread_local std::vector<u64> handles;
            handles.clear();
            handles.push_back(u64(VkDescriptorSetLayout(layout)));
            for (const auto& write : writes) {
                for (u32 n = 0; n < write.descriptorCount; ++n) {
                    if (write.pBufferInfo) {
                        handles.push_back(u64(VkBuffer(write.pBufferInfo[n].buffer)));
                    } else if (write.pImageInfo) {
                        handles.push_back(u64(VkImageView(write.pImageInfo[n].imageView)));
                        handles.push_back(u64(VkSampler(write.pImageInfo[n].sampler)));
                    }
                }
            }
            if (!StoreLongSet(key_hash, key_check, layout, set, handles)) {
                // FIX-GTS-503: written again once the GPU ran this list.
                long_sets.retired.push_back({ListMark(r.scheduler.CurrentTick() + 1), layout_key, set});
                NoteMark(3, r.scheduler.CurrentTick() + 1);
            }
        } else if (cacheable) s.descriptor_sets.Store(key_hash, descriptor_key, set);
        sets[index] = set;
    }} catch(...) {
        // A partially built immediate draw may already have published earlier sets.
        // Keep its borrowed payload alive until all such writes have been applied.
        if(pending) {
            pending->Flush(vk_device,PendingDescriptorUpdates::Exception);
            if(!updates.empty()) {vk_device.updateDescriptorSets(updates,{});NATIVE_DIAGNOSTIC(++pending->actual_calls);}
        }
        throw;
    }
    if (alloc_diag) descriptor_alloc_metrics.Draw(alloc_kind, alloc_misses);
    if(parallel_binding_capture) {
        if(deferred && pending->staged_rows!=staged_before)NATIVE_DIAGNOSTIC(++pending->logical_draws);
        if(!updates.empty()) {trace.Next(6);vk_device.updateDescriptorSets(updates,{});
            if(pending){NATIVE_DIAGNOSTIC(++pending->actual_calls);NATIVE_DIAGNOSTIC(++pending->logical_draws);NATIVE_DIAGNOSTIC(++pending->immediate_draws);}}
        // FIX-GTS-394: the offsets the worker binds each dynamic set with. A draw with more
        // of them than a packet holds loses that set, and is recorded by the recorder.
        auto& capture=*parallel_binding_capture;
        capture.dynamic_counts={};capture.dynamic_offsets.clear();
        for(u32 index=0;index<sets.size();++index) {
            const auto& offsets=dynamic_offsets[index];
            if(!sets[index] || offsets.empty())continue;
            if(offsets.size()>capture.dynamic_offsets.capacity()-capture.dynamic_offsets.size()) {
                sets[index]=vk::DescriptorSet{};continue;
            }
            capture.dynamic_counts[index]=static_cast<u8>(offsets.size());
            capture.dynamic_offsets.insert(capture.dynamic_offsets.end(),offsets.begin(),offsets.end());
        }
        capture.sets=sets;
        return;
    }
    std::array<vk::DescriptorSet, Shader::Backend::MaxDescriptorSets> bind_run{};
    u32 bind_first = 0, bind_count = 0;
    const auto flush_bind_run = [&] {
        if (!bind_count) return;
        trace.Next(8);
        cmdbuf.bindDescriptorSets(bind_point, pipeline.GetLayout(), bind_first,
                                  vk::ArrayProxy<const vk::DescriptorSet>{bind_count, bind_run.data()}, {});
        if (alloc_diag) { descriptor_bind_sets[alloc_kind] += bind_count; ++descriptor_bind_runs[alloc_kind]; if (bind_count > 1) ++descriptor_bind_multi[alloc_kind]; }
        if (reuse) {
            for (u32 i = 0; i < bind_count; ++i)
                s.binding_commands.NoteSet(bind_first + i, bind_run[i]);
        }
        bind_count = 0;
    };
    // PERF-GTS-371 (SHADGT_ASYNC_DESCRIPTOR_UPDATES=1): a race draw allocates and writes about two
    // new descriptor sets (1,040,164 sets for 514,080 draws in 10 s, 3% reused), each write a
    // driver call on the recorder. The sets are new, so nothing binds them before the binds
    // recorded below: the writes go into the command ring ahead of those binds and are made by
    // the command thread (5 to 7% busy) when it replays them.
    static const bool async_updates = [] {
        const char* env = std::getenv("SHADGT_ASYNC_DESCRIPTOR_UPDATES");
        return env && env[0] == '1';
    }();
    Native::CommitDescriptorBatch(updates,sets,pipeline.PushSet(),by_set,
        [&](const auto& all) {
            trace.Next(6);
            const vk::ArrayProxy<const vk::WriteDescriptorSet> proxy{u32(all.size()), all.data()};
            if (async_updates && cmdbuf.updateDescriptorSets(vk_device, proxy)) {
                NATIVE_DIAGNOSTIC(++stats.descriptor_async_updates);
                return;
            }
            vk_device.updateDescriptorSets(all,{});
        },
        [&](u32 index,const auto& writes) {
            static thread_local std::vector<u64> signature;
            signature.clear();
            bool cacheable = reuse;
            if (reuse) for (const auto& write : writes) {
                if (write.pNext || write.pTexelBufferView ||
                    (bool(write.pBufferInfo) == bool(write.pImageInfo))) {
                    cacheable = false;
                    break;
                }
                signature.push_back(write.dstBinding);
                signature.push_back(write.dstArrayElement);
                signature.push_back(u64(write.descriptorType));
                signature.push_back(write.descriptorCount);
                for (u32 n = 0; n < write.descriptorCount; ++n) {
                    if (write.pBufferInfo) {
                        const auto& info = write.pBufferInfo[n];
                        signature.push_back(u64(VkBuffer(info.buffer)));
                        signature.push_back(info.offset);
                        signature.push_back(info.range);
                    } else {
                        const auto& info = write.pImageInfo[n];
                        signature.push_back(u64(VkSampler(info.sampler)));
                        signature.push_back(u64(VkImageView(info.imageView)));
                        signature.push_back(u64(info.imageLayout));
                    }
                }
            }
            if (cacheable && s.binding_commands.SamePushed(index, signature)) return;
            flush_bind_run();
            trace.Next(2);cmdbuf.pushDescriptorSetKHR(bind_point,pipeline.GetLayout(),index,writes);
            if (cacheable) s.binding_commands.NotePushed(index, signature);
            else if (reuse) s.binding_commands.ForgetSet(index);
        },
        [&](u32 index,vk::DescriptorSet set) {
            if (const auto& offsets = dynamic_offsets[index]; !offsets.empty()) {
                // PERF-GTS-374: the same set with other offsets is another binding.
                flush_bind_run();
                trace.Next(8);
                cmdbuf.bindDescriptorSets(bind_point, pipeline.GetLayout(), index, set,
                    vk::ArrayProxy<const u32>{static_cast<u32>(offsets.size()), offsets.data()});
                if (reuse) s.binding_commands.ForgetSet(index);
                return;
            }
            if (reuse && s.binding_commands.SameSet(index, set)) return;
            if (bind_count && index != bind_first + bind_count) flush_bind_run();
            if (!bind_count) bind_first = index;
            bind_run[bind_count++] = set;
        });
    flush_bind_run();
}

} // namespace Vulkan
