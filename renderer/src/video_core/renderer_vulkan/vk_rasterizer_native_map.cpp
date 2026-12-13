// FEAT-SGT-079 (SHADGT_RECORDER_B_MAP=1, counting only): the region map's books, counted for the
// region map design's first slice. Nothing kept here is read by anything but these counts; with
// the switch off no hook calls in here. At SHADGT_RECORDER_B_DOWNSTREAM=9 (S9) the page books
// kept here are the sequencer's own: it places and records region and mirror page copies from them.
#include "video_core/renderer_vulkan/vk_rasterizer_native_internal.h"
#include <map>
#include <set>
#include <unordered_set>

namespace Vulkan {

namespace {
using MapPipe = AmdGpu::DrawPipe;
constexpr u32 MapOwnersMax = 2;     // owners the books are kept for (DrawPipe::OwnerCount today)
constexpr u64 MapReadCap = 256;     // pages one read looks at; the rest are counted as clipped
constexpr u64 MapStampCap = 4096;   // pages a cleared range stamps
constexpr size_t MapLogSize = 1024; // structure changes kept for the read checks
constexpr u32 MapSlotBits = 17;     // page stamps, by hash (a newer page in a slot replaces it)
constexpr size_t MapDistinctCap = size_t{1} << 16;

thread_local u8 t_map_use = 0;
thread_local u8 t_map_pic = 0;
thread_local u8 t_map_route = 0;

/// The deal's owner of a job: a second owner's draw is the second's, everything else the first's.
u8 MapDealOwner(u64 job) {
    return (MapPipe::JobInfoOf(job) & 0xff) == 2 ? 1 : 0;
}

/// A recorder thread's job, when it could start before other owners' jobs: for each other owner,
/// its jobs queued before this one (`before`), the first of them after this job's anchor
/// (`upper`: those from there on could still be unrecorded if it ran ahead), and the first not
/// recorded when this job's run started (`low`, sampled before the turn wait as the ahead line's
/// "not done yet" is; never below `upper`).
struct MapReader {
    u64 job = 0;
    bool ahead = false, sampled = false;
    u8 me = 0;
    std::array<u64, MapOwnersMax> before{}, upper{}, low{};
};
thread_local MapReader t_map_reader;

struct MapWriter {
    u64 job = 0, idx = 0; ///< idx: the owner's jobs queued before this one
    u8 owner = 0xff;      ///< 0xff: no job (another thread, or work outside a job)
};

/// 0: not a conflict; 1: the writer is another owner's job after the reader's anchor (upper
/// bound); 2: and it was not recorded when the reader's run started.
u32 MapConflict(const MapReader& r, u8 owner, u64 job, u64 idx) {
    if (owner >= MapOwnersMax || owner == r.me || job == 0 || job >= r.job ||
        r.job - job >= MapPipe::JobBooksWindow() / 2) {
        return 0; // its own owner's, no job, or old enough to be done
    }
    if (idx < r.upper[owner] || idx >= r.before[owner]) {
        return 0;
    }
    return idx >= r.low[owner] ? 2 : 1;
}

u64 MapNs(std::chrono::steady_clock::time_point from) {
    return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now() - from)
                   .count());
}

template <typename Map>
void MapEraseIn(Map& map, VAddr begin, VAddr end) {
    map.erase(map.lower_bound(begin), map.lower_bound(end));
}
} // namespace

/// One change of the page books for the sequencer's shadow: met by the sequencer where a
/// recorder's ring has it (a marker), or taken from the queue before the next marker numbered
/// after it.
struct NativeRenderer::MapEvent {
    enum Kind : u8 { Set, Clear, Range, Downloads, Take, Use }; ///< Use: FEAT-SGT-079 (S9)
    u64 seq = 0;
    u8 kind = 0, book = 0;
    VAddr a = 0, b = 0;
    std::vector<VAddr> pages;
    std::vector<std::array<VAddr, 3>> marks; ///< page, from, to
    std::unique_ptr<MapTakeNote> take;
};

struct NativeRenderer::MapBooks {
    using Counter = std::atomic<u64>;
    using Tri = std::array<Counter, 3>;
    static void Add(Counter& c, u64 n = 1) {
        c.fetch_add(n, std::memory_order_relaxed);
    }
    static u64 Take(Counter& c) {
        return c.exchange(0, std::memory_order_relaxed);
    }

    // 1. Changes and page marks by the thread that made them: 0 a recorder in a job, 1 a recorder
    // outside one (idle hook, urgent work, leave and end items), 2 another thread.
    std::array<Tri, MapChanges> changes{};
    std::array<std::array<Tri, 2>, MapPageBooks> marks{}; ///< pages [book][cleared, set][thread]
    std::array<Counter, MapPageBooks> range_clears{};     ///< ranges cleared whole (drops, unmaps)
    // 2. Page works [region, mirror].
    std::array<Counter, 2> works{}, work_pages{}, work_bytes{}, work_ns{}, work_ended{};
    // 5. Lists.
    Counter lists{}, lists_runs{}, lists_spans{}, lists_owner{}, lists_no_job{}, item_stamps{};
    // 6. Map reads in picture work [pic][route], and those works.
    std::array<Tri, 3> pic_reads{};
    std::array<Counter, 3> pic_works{};
    // 3. Reads by jobs that could start ahead.
    std::array<Counter, MapOwnersMax> jobs_checked{}, reads_checked{};
    Counter jobs_unsampled{}, reads_clipped{}, owners_over{}, distinct_over{};
    /// [upper, sampled][book][value, shape, books][none, copy, not repairable, no repair asked]
    std::array<std::array<std::array<std::array<Counter, 4>, 3>, MapBooksAll>, 2> reads{};
    std::array<std::array<Counter, MapBooksAll>, 2> converse{}; ///< [def][book]
    std::mutex distinct_mutex; ///< leaf
    std::array<std::unordered_set<u64>, 2> read_keys, write_keys; ///< book << 56 ^ entry

    struct Slot {
        std::atomic<u64> key{0};
        std::array<std::atomic<u64>, MapOwnersMax> job{}, idx{};
        std::array<std::atomic<u8>, MapOwnersMax> flags{}; ///< 1 changed; 2, 4 read ahead (def)
        std::atomic<u8> last{0xff};
    };
    std::unique_ptr<Slot[]> slots{new Slot[size_t{1} << MapSlotBits]};
    std::array<std::array<Counter, MapOwnersMax>, MapPageBooks> page_last{}; ///< newest idx + 1

    struct LogEntry {
        u64 seq = 0, job = 0, idx = 0;
        VAddr begin = 0, end = 0;
        u8 change = 0, owner = 0xff, counted = 0;
    };
    std::mutex log_mutex; ///< leaf
    std::array<LogEntry, MapLogSize> log{};
    u64 log_count = 0;
    std::array<Counter, MapOwnersMax> log_last{}; ///< newest idx + 1

    // 4. The sequencer's shadow.
    Counter seq{0};
    std::mutex queue_mutex; ///< leaf
    std::map<u64, std::shared_ptr<MapEvent>> queued;
    Counter events_marked{}, events_queued{}, queued_applied{}, queue_dropped{};
    /// Sequencer only: the page books by page (dirty: the first and the last seq that filed
    /// it since it was taken).
    std::map<VAddr, std::pair<u64, u64>> rdirty, mdirty;
    std::map<VAddr, u64> cpu;
    std::set<VAddr> gpu;
    std::map<VAddr, std::vector<std::array<u64, 3>>> dl; ///< page: (seq, from, to)
    u64 last_seq = 0;
    Counter went_back{}, takes_no_ring{}, kind_pages{}, kind_differs{}, model_differs{}, shadow_ns{};
    std::array<Counter, 2> takes{}, take_pages{}, set_differs{}, would_skip{}, would_add{}, slot_skips{};
    bool logged = false;

    // FEAT-SGT-079 (SHADGT_RECORDER_B_DOWNSTREAM=9, S9): page tickets [region, mirror]. Written by
    // recorders (tickets, pages, bytes, recorder ns, left on the recorder); placed by the
    // sequencer: slots run, pages and bytes copied, pages skipped (its book: not due), slots that
    // copied nothing, pages its book had due in the range but not in the ticket, pages copied
    // again with no filing between (must be 0), users that found nothing to copy, and of them
    // those whose range the book had a page due in before them (must be 0).
    std::array<Counter, 2> s9_tickets{}, s9_ticket_pages{}, s9_ticket_bytes{}, s9_recorder_ns{}, s9_left{};
    std::array<Counter, 2> s9_slots{}, s9_pages{}, s9_bytes{}, s9_skipped{}, s9_empty{}, s9_missing{};
    std::array<Counter, 2> s9_twice{}, s9_uses{}, s9_use_early{};
    /// Region pages: copy kind against the recorder's old choice and the model against the live
    /// books (both must be 0 in turn), the recorder's choice used where the ticket cannot carry
    /// the sequencer's (must be 0), runs the sequencer found itself, pages whose downloads it
    /// copied; sequencer time placing.
    Counter s9_kind_pages{}, s9_kind_differs{}, s9_model_differs{}, s9_fallback{}, s9_runs_here{};
    Counter s9_download_pages{}, s9_ns{};
    /// Sequencer only: pages it copied that were not filed again since [region, mirror].
    std::array<std::set<VAddr>, 2> placed;

    static size_t SlotOf(u64 key) {
        return size_t((key * 0x9E3779B97F4A7C15ull) >> (64 - MapSlotBits));
    }
    static u64 PageKey(u8 book, VAddr page) {
        return (page & ~VAddr{0xfff}) | VAddr(book + 1);
    }
    static u32 Thread() {
        if (!t_ctx) return 2;
        return !MapPipe::JobItem() && MapPipe::JobNumber() != 0 ? 0 : 1;
    }
    static MapWriter Writer() {
        MapWriter w;
        if (!t_ctx || MapPipe::JobItem()) return w;
        w.job = MapPipe::JobNumber();
        if (w.job == 0) return w;
        w.owner = MapDealOwner(w.job);
        w.idx = MapPipe::OwnerJobsBefore(w.owner, w.job);
        return w;
    }
    const MapReader* Reader() {
        if (!t_ctx || MapPipe::JobItem()) return nullptr;
        const u64 job = MapPipe::JobNumber();
        if (job == 0) return nullptr;
        MapReader& r = t_map_reader;
        if (r.job != job) {
            r.job = job;
            r.ahead = false;
            const u64 ahead = MapPipe::JobAheadOf(job) & 0xffffffff;
            if (ahead != 0 && MapPipe::OwnerCount() > MapOwnersMax) {
                Add(owners_over);
            } else if (ahead != 0) {
                r.ahead = true;
                r.me = MapDealOwner(job);
                r.sampled = true;
                const u64 run = MapPipe::JobInfoOf(job) >> 8;
                for (u32 o = 0; o < MapOwnersMax; ++o) {
                    const u64 before = MapPipe::OwnerJobsBefore(o, job);
                    r.before[o] = before;
                    r.upper[o] = before - std::min(before, ahead);
                    u64 done = 0;
                    if (o == r.me) {
                        r.low[o] = before;
                    } else if (MapPipe::AheadRunDone(run, o, done)) {
                        r.low[o] = std::max(r.upper[o], done);
                    } else {
                        r.low[o] = before; // no sample: none counted as not done
                        r.sampled = false;
                    }
                }
                Add(jobs_checked[r.me]);
                if (!r.sampled) Add(jobs_unsampled);
            }
        }
        if (!r.ahead) return nullptr;
        Add(reads_checked[r.me]);
        return &r;
    }
    void Distinct(std::unordered_set<u64>& set, u8 book, u64 key) {
        std::scoped_lock lock{distinct_mutex};
        if (set.size() >= MapDistinctCap) {
            Add(distinct_over);
            return;
        }
        set.insert(u64(book) << 56 ^ key);
    }
    void ReadEvent(u32 c, u8 book, u8 use, u8 repair, u64 key) {
        const u8 u = use == MapValue ? 0 : use == MapBooksOnly ? 2 : 1;
        const u8 rep = use == MapBooksOnly ? 3 : repair;
        for (u32 d = 0; d < 2; ++d) {
            if (c > d) {
                Add(reads[d][book][u][rep]);
                Distinct(read_keys[d], book, key);
            }
        }
    }
    void Stamp(u8 book, VAddr page, const MapWriter& w, bool changed) {
        const u64 key = PageKey(book, page);
        Slot& s = slots[SlotOf(key)];
        if (s.key.load(std::memory_order_relaxed) != key) {
            s.key.store(key, std::memory_order_relaxed);
            for (u32 o = 0; o < MapOwnersMax; ++o) {
                s.job[o].store(0, std::memory_order_relaxed);
                s.idx[o].store(0, std::memory_order_relaxed);
                s.flags[o].store(0, std::memory_order_relaxed);
            }
        }
        if (w.owner >= MapOwnersMax) {
            s.last.store(0xff, std::memory_order_relaxed);
            return;
        }
        s.job[w.owner].store(w.job, std::memory_order_relaxed);
        s.idx[w.owner].store(w.idx, std::memory_order_relaxed);
        s.flags[w.owner].store(changed ? 1 : 0, std::memory_order_relaxed);
        s.last.store(w.owner, std::memory_order_relaxed);
        Counter& newest = page_last[book][w.owner];
        if (newest.load(std::memory_order_relaxed) < w.idx + 1) {
            newest.store(w.idx + 1, std::memory_order_relaxed);
        }
    }
    bool PageWritten(const MapReader& r, u8 book) const {
        for (u32 o = 0; o < MapOwnersMax; ++o) {
            if (o != r.me && page_last[book][o].load(std::memory_order_relaxed) > r.upper[o]) {
                return true;
            }
        }
        return false;
    }
    void ReadPage(const MapReader& r, u8 book, VAddr page, u8 use) {
        const u64 key = PageKey(book, page);
        Slot& s = slots[SlotOf(key)];
        if (s.key.load(std::memory_order_relaxed) != key) return;
        const u8 last = s.last.load(std::memory_order_relaxed);
        for (u8 o = 0; o < MapOwnersMax; ++o) {
            const u64 job = s.job[o].load(std::memory_order_relaxed);
            const u32 c = MapConflict(r, o, job, s.idx[o].load(std::memory_order_relaxed));
            if (c == 0) continue;
            const u8 f = s.flags[o].load(std::memory_order_relaxed);
            u8 now = f;
            for (u32 d = 0; d < 2; ++d) {
                if (c > d && !(f & (2 << d))) { // the write, read ahead: counted once
                    now |= u8(2 << d);
                    Add(converse[d][book]);
                    Distinct(write_keys[d], book, page);
                }
            }
            if (now != f) s.flags[o].store(now, std::memory_order_relaxed);
            if (o == last) ReadEvent(c, book, use, (f & 1) ? 1 : 0, page);
        }
    }
    void Log(u8 change, VAddr begin, VAddr end, const MapWriter& w) {
        std::scoped_lock lock{log_mutex};
        LogEntry& e = log[log_count % MapLogSize];
        e = LogEntry{.seq = ++log_count, .job = w.job, .idx = w.idx, .begin = begin, .end = end,
                     .change = change, .owner = w.owner};
        if (w.owner < MapOwnersMax && log_last[w.owner].load(std::memory_order_relaxed) < w.idx + 1) {
            log_last[w.owner].store(w.idx + 1, std::memory_order_relaxed);
        }
    }
    void ReadStructure(const MapReader& r, VAddr begin, VAddr end, u8 use) {
        bool written = false;
        for (u32 o = 0; o < MapOwnersMax; ++o) {
            written |= o != r.me && log_last[o].load(std::memory_order_relaxed) > r.upper[o];
        }
        if (!written || begin >= end) return;
        std::scoped_lock lock{log_mutex};
        bool newest = true;
        u32 left = 0; // other owners whose older changes all lie before the anchor
        for (u32 o = 0; o < MapOwnersMax; ++o) left += o != r.me;
        std::array<bool, MapOwnersMax> passed{};
        const u64 n = std::min<u64>(log_count, MapLogSize);
        for (u64 i = 0; i < n && left != 0; ++i) {
            LogEntry& e = log[(log_count - 1 - i) % MapLogSize];
            if (e.owner < MapOwnersMax && e.owner != r.me && e.job != 0 && e.job < r.job &&
                e.idx < r.upper[e.owner]) {
                if (!passed[e.owner]) {
                    passed[e.owner] = true;
                    --left;
                }
                continue;
            }
            if (e.begin >= end || e.end <= begin) continue;
            const u32 c = MapConflict(r, e.owner, e.job, e.idx);
            const u8 book = e.change >= MapMirrorMade ? MapMirrors : MapRegions;
            if (newest) { // what the read finds is the newest change over it
                newest = false;
                if (c != 0) {
                    // The design's repair table: a lower job's mirror make needs none (the read
                    // binds in place, as it did); a make met by another owner's region make of
                    // different extents (the two would merge into a region neither recorded)
                    // cannot be copied right; the rest are copies between lists.
                    const bool other_extents = e.begin != begin || e.end != end;
                    const u8 repair = e.change == MapMirrorMade ? 0
                                      : use == MapMake && e.change <= MapRegionMerged && other_extents ? 2
                                                                                                       : 1;
                    ReadEvent(c, book, use, repair, e.seq);
                }
            }
            for (u32 d = 0; d < 2; ++d) {
                if (c > d && !(e.counted & (1 << d))) {
                    e.counted |= u8(1 << d);
                    Add(converse[d][book]);
                    Distinct(write_keys[d], book, e.seq);
                }
            }
        }
    }
    void PicRead() {
        Add(pic_reads[std::min<u8>(t_map_pic, 2)][std::min<u8>(t_map_route, 2)]);
    }

    // The sequencer's side.
    void Run(const std::shared_ptr<MapEvent>& e, vk::CommandBuffer cmd = {}) {
        const auto from = std::chrono::steady_clock::now();
        std::vector<std::shared_ptr<MapEvent>> due;
        {
            std::scoped_lock lock{queue_mutex};
            const auto end = queued.lower_bound(e->seq);
            for (auto it = queued.begin(); it != end; it = queued.erase(it)) {
                due.push_back(std::move(it->second));
            }
        }
        for (const auto& q : due) {
            Add(queued_applied);
            Apply(*q);
        }
        if (e->seq < last_seq) {
            Add(went_back); // replayed after a change numbered later
        } else {
            last_seq = e->seq;
        }
        Apply(*e, cmd);
        Add(shadow_ns, MapNs(from));
    }
    void Apply(const MapEvent& e, vk::CommandBuffer cmd = {}) {
        switch (e.kind) {
        case MapEvent::Set:
            for (const VAddr page : e.pages) {
                if (e.book == MapRegionDirty || e.book == MapMirrorDirty) {
                    auto& dirty = e.book == MapRegionDirty ? rdirty : mdirty;
                    const auto [it, fresh] = dirty.try_emplace(page, e.seq, e.seq);
                    if (!fresh) it->second.second = e.seq;
                    auto& copied = placed[e.book == MapRegionDirty ? 0 : 1]; // FEAT-SGT-079 (S9)
                    if (!copied.empty()) copied.erase(page);
                }
                if (e.book == MapGpuPages) gpu.insert(page);
            }
            break;
        case MapEvent::Clear:
            for (const VAddr page : e.pages) {
                if (e.book == MapRegionDirty) rdirty.erase(page), placed[0].erase(page);
                if (e.book == MapMirrorDirty) mdirty.erase(page), placed[1].erase(page);
                if (e.book == MapCpuPages) cpu.erase(page);
                if (e.book == MapGpuPages) gpu.erase(page);
                if (e.book == MapDownloads) dl.erase(page);
            }
            break;
        case MapEvent::Range:
            if (e.book == MapRegionDirty) MapEraseIn(rdirty, e.a, e.b), MapEraseIn(placed[0], e.a, e.b);
            if (e.book == MapMirrorDirty) MapEraseIn(mdirty, e.a, e.b), MapEraseIn(placed[1], e.a, e.b);
            if (e.book == MapCpuPages) MapEraseIn(cpu, e.a, e.b);
            if (e.book == MapGpuPages) MapEraseIn(gpu, e.a, e.b);
            if (e.book == MapDownloads) MapEraseIn(dl, e.a, e.b);
            break;
        case MapEvent::Downloads:
            for (const auto& [page, from, to] : e.marks) dl[page].push_back({e.seq, from, to});
            break;
        case MapEvent::Take:
            if (e.take && e.take->real) {
                TakeReal(*e.take, cmd); // FEAT-SGT-079 (S9)
            } else if (e.take) {
                Take(*e.take);
            }
            break;
        case MapEvent::Use: { // FEAT-SGT-079 (S9): a user that found nothing to copy in its range
            const u32 m = e.book == MapMirrorDirty ? 1 : 0;
            const auto& dirty = m ? mdirty : rdirty;
            Add(s9_uses[m]);
            for (auto it = dirty.lower_bound(e.a); it != dirty.end() && it->first < e.b; ++it) {
                if (it->second.first < e.seq) { // filed before this user, and not copied
                    Add(s9_use_early[m]);
                    break;
                }
            }
            break;
        }
        default:
            break;
        }
    }
    /// The page set the sequencer would take: pages filed before the recorder's take, in its
    /// range, from its own book; compared with what the recorder took.
    std::vector<VAddr> TakeSet(const MapTakeNote& t, std::map<VAddr, std::pair<u64, u64>>& dirty) {
        const u32 m = t.mirror ? 1 : 0;
        Add(takes[m]);
        Add(take_pages[m], t.pages.size());
        std::vector<VAddr> chosen;
        for (auto it = dirty.lower_bound(t.begin); it != dirty.end() && it->first < t.end;) {
            if (it->second.first >= t.take_seq) {
                ++it; // filed after the take: still dirty, as on the recorder
            } else if (it->second.second > t.take_seq) {
                chosen.push_back(it->first); // and filed again after it: dirty again
                it->second.first = it->second.second;
                ++it;
            } else {
                chosen.push_back(it->first);
                it = dirty.erase(it);
            }
        }
        std::vector<VAddr> skip, extra;
        std::ranges::set_difference(t.pages, chosen, std::back_inserter(skip));
        std::ranges::set_difference(chosen, t.pages, std::back_inserter(extra));
        if (!skip.empty() || !extra.empty()) Add(set_differs[m]);
        Add(would_skip[m], skip.size());
        Add(would_add[m], extra.size());
        if (!t.pages.empty() && skip.size() == t.pages.size()) Add(slot_skips[m]);
        return chosen;
    }
    void Take(const MapTakeNote& t) {
        if (t.mirror) {
            TakeSet(t, mdirty);
            return;
        }
        TakeSet(t, rdirty);
        // The copy kind per page from its own G books, as regions.cpp's refresh decides it.
        for (size_t i = 0; i < t.pages.size() && i < t.kinds.size(); ++i) {
            const VAddr page = t.pages[i];
            std::vector<std::pair<VAddr, VAddr>> downloads;
            if (const auto it = dl.find(page); it != dl.end()) {
                auto& marks_here = it->second;
                std::erase_if(marks_here, [&](const auto& m) {
                    if (m[0] >= t.consume_seq) return false; // marked after the recorder took them
                    Native::AddPageDownloadRange(downloads, m[1], m[2]);
                    return true;
                });
                if (marks_here.empty()) dl.erase(it);
            }
            const auto known = cpu.find(page);
            const bool was_recent = known != cpu.end() && t.frame >= known->second &&
                                    t.frame - known->second <= 600;
            const bool gpu_wrote = gpu.erase(page) != 0;
            const u64 page_bytes = std::min<u64>(4096, t.limit - page);
            const u8 facts = t.facts[i];
            const u8 kind = MapCopyKind(facts, t.flags, was_recent, gpu_wrote, downloads, page, page_bytes);
            Add(kind_pages);
            if (kind != t.kinds[i]) Add(kind_differs);
            if (t.live_kinds[i] != t.kinds[i]) Add(model_differs);
            if (!(facts & MapTakeNote::Remapped) && !(facts & MapTakeNote::OpenedAhead) &&
                (downloads.empty() || (facts & MapTakeNote::Before))) {
                cpu[page] = t.frame;
            }
            if ((kind & 7) == 5 && (facts & MapTakeNote::Changed)) cpu[page] = t.frame;
        }
    }

    /// FEAT-SGT-079 (S9): the changed runs of a page against its snapshot, as regions.cpp's
    /// refresh finds them (16-byte pieces, gaps under 64 bytes joined).
    static void Runs(const u8* now, const u8* before, u64 page_bytes, std::vector<std::pair<u16, u16>>& out) {
        constexpr u64 Piece = 16;
        if (std::memcmp(now, before, page_bytes) == 0) return;
        u64 run_begin = 0, run_end = 0;
        bool in_run = false;
        for (u64 at = 0; at < page_bytes; at += Piece) {
            const u64 n = std::min(Piece, page_bytes - at);
            if (std::memcmp(now + at, before + at, n) == 0) continue;
            if (in_run && at - run_end < 64) {
                run_end = at + n;
                continue;
            }
            if (in_run) out.emplace_back(u16(run_begin), u16(run_end - run_begin));
            in_run = true;
            run_begin = at;
            run_end = at + n;
        }
        if (in_run) out.emplace_back(u16(run_begin), u16(run_end - run_begin));
    }

    /// FEAT-SGT-079 (S9): a page ticket's slot, met in replay order. The pages the sequencer's
    /// own dirty book has due for the take are copied here, each by the kind its own cpu_pages,
    /// gpu_pages and downloaded_ranges books give; the rest are skipped. The recorder's old
    /// choice is the shadow. Only the ticket and these books are touched.
    void TakeReal(const MapTakeNote& t, vk::CommandBuffer cmd) {
        const auto from = std::chrono::steady_clock::now();
        const u32 m = t.mirror ? 1 : 0;
        auto& dirty = t.mirror ? mdirty : rdirty;
        const std::vector<VAddr> chosen = TakeSet(t, dirty);
        Add(s9_slots[m]);
        u64 copied_pages = 0, copied_bytes = 0;
        const auto copy = [&](const MapTakeNote::Copy& c, VAddr lo, VAddr hi) {
            lo = std::max(lo, c.at);
            hi = std::min(hi, c.at + c.size);
            if (lo >= hi || !cmd) return;
            cmd.copyBuffer(c.src, t.dst,
                           vk::BufferCopy{.srcOffset = c.src_offset + (lo - c.at),
                                          .dstOffset = lo - t.base,
                                          .size = hi - lo});
            copied_bytes += hi - lo;
        };
        const auto note_placed = [&](VAddr page) {
            if (dirty.contains(page)) return; // filed again after the take: due again, rightly
            if (placed[m].size() >= (size_t{1} << 20)) placed[m].clear();
            if (!placed[m].insert(page).second) Add(s9_twice[m]);
        };
        {
            std::vector<VAddr> missing;
            std::ranges::set_difference(chosen, t.pages, std::back_inserter(missing));
            Add(s9_missing[m], missing.size());
        }
        if (t.mirror) {
            std::vector<VAddr> due;
            std::ranges::set_intersection(t.pages, chosen, std::back_inserter(due));
            Add(s9_skipped[m], t.pages.size() - due.size());
            if (due.size() == t.pages.size()) {
                for (const auto& c : t.mirror_copies) copy(c, c.at, c.at + c.size);
            } else {
                for (const auto& c : t.mirror_copies) {
                    for (auto it = std::ranges::lower_bound(due, c.at & ~VAddr{0xfff});
                         it != due.end() && *it < c.at + c.size; ++it) {
                        copy(c, *it, *it + 4096);
                    }
                }
            }
            for (const VAddr page : due) note_placed(page);
            copied_pages = due.size();
        } else {
            std::vector<size_t> download_pages;
            for (size_t i = 0; i < t.pages.size() && i < t.data.size() && i < t.kinds.size(); ++i) {
                const VAddr page = t.pages[i];
                if (!std::ranges::binary_search(chosen, page)) {
                    Add(s9_skipped[m]);
                    continue;
                }
                const MapTakeNote::PageData& d = t.data[i];
                std::vector<std::pair<VAddr, VAddr>> downloads;
                if (const auto it = dl.find(page); it != dl.end()) {
                    auto& marks_here = it->second;
                    std::erase_if(marks_here, [&](const auto& mark) {
                        if (mark[0] >= t.consume_seq) return false; // marked after the recorder took them
                        Native::AddPageDownloadRange(downloads, mark[1], mark[2]);
                        return true;
                    });
                    if (marks_here.empty()) dl.erase(it);
                }
                const auto known = cpu.find(page);
                const bool was_recent = known != cpu.end() && t.frame >= known->second &&
                                        t.frame - known->second <= 600;
                const bool gpu_wrote = gpu.erase(page) != 0;
                const u64 page_bytes = std::min<u64>(4096, t.limit - page);
                const u8 facts = t.facts[i];
                u8 kind = MapCopyKind(facts, t.flags, was_recent, gpu_wrote, downloads, page, page_bytes);
                Add(s9_kind_pages);
                Add(kind_pages);
                if (kind != t.kinds[i]) {
                    Add(s9_kind_differs);
                    Add(kind_differs);
                }
                if (t.live_kinds[i] != t.kinds[i]) {
                    Add(s9_model_differs);
                    Add(model_differs);
                }
                // What the ticket carries for this kind; else the recorder's own choice, whose
                // material it always carries (counted: must be 0).
                const u8 base = kind & 7;
                const bool snapshot = (base == 1 || base == 4 || base == 5) && !(kind & 16);
                bool ok = downloads == d.downloads && (!snapshot || d.upload) &&
                          (base != 2 || !d.whole.empty());
                std::vector<std::pair<u16, u16>> found;
                const std::vector<std::pair<u16, u16>>* runs = &d.runs;
                if (ok && base == 5 && !d.runs_known) {
                    if (t.bytes && i < t.before.size() && t.before[i]) {
                        Runs(t.bytes.get() + i * 4096, t.before[i]->data(), page_bytes, found);
                        runs = &found;
                        Add(s9_runs_here);
                    } else {
                        ok = false;
                    }
                }
                if (!ok) {
                    kind = t.kinds[i];
                    runs = &d.runs;
                    Add(s9_fallback);
                }
                const auto snap = [&](u64 off, u64 len) {
                    if (kind & 16) return; // the whole page comes from its download
                    copy({d.upload, d.upload_offset, page, page_bytes}, page + off, page + off + len);
                };
                switch (kind & 7) {
                case 1:
                case 4:
                    snap(0, page_bytes);
                    break;
                case 2:
                    for (const auto& c : d.whole) copy(c, c.at, c.at + c.size);
                    break;
                case 5:
                    for (const auto& [off, len] : *runs) snap(off, len);
                    break;
                default:
                    break;
                }
                if ((kind & 7) != 1 && (kind & 8)) download_pages.push_back(i);
                // Its books, as the recorder's refresh keeps cpu_pages.
                if (!(facts & MapTakeNote::Remapped) && !(facts & MapTakeNote::OpenedAhead) &&
                    (downloads.empty() || (facts & MapTakeNote::Before))) {
                    cpu[page] = t.frame;
                }
                if ((kind & 7) == 5 && !runs->empty()) cpu[page] = t.frame;
                note_placed(page);
                ++copied_pages;
            }
            if (!download_pages.empty() && cmd) {
                // PERF-SGT-446: all CPU copies first, one barrier, then the downloads over them.
                const vk::MemoryBarrier2 after_cpu_copy{
                    .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
                    .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                    .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
                    .dstAccessMask = vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite};
                cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &after_cpu_copy});
                for (const size_t i : download_pages) {
                    for (const auto& group : t.data[i].download_copies) {
                        for (const auto& c : group) copy(c, c.at, c.at + c.size);
                    }
                }
                Add(s9_download_pages, download_pages.size());
            }
        }
        if (copied_pages == 0) Add(s9_empty[m]);
        Add(s9_pages[m], copied_pages);
        Add(s9_bytes[m], copied_bytes);
        Add(s9_ns, MapNs(from));
    }
};

bool NativeRenderer::MapCountWanted() {
    static const bool on = [] {
        const char* env = std::getenv("SHADGT_RECORDER_B_MAP");
        return env && env[0] == '1';
    }();
    return on;
}

NativeRenderer::MapBooks& NativeRenderer::Map() {
    static MapBooks* const books = new MapBooks(); // never freed: markers may run at teardown
    return *books;
}

u8 NativeRenderer::MapSetUse(u8 use) {
    return std::exchange(t_map_use, use);
}

u8 NativeRenderer::MapSetPic(u8 pic) {
    if (pic != MapPicNone && t_map_pic == MapPicNone) {
        MapBooks::Add(Map().pic_works[std::min<u8>(pic, 2)]);
    }
    return std::exchange(t_map_pic, pic);
}

u8 NativeRenderer::MapSetRoute(u8 route) {
    return std::exchange(t_map_route, route);
}

u8 NativeRenderer::MapCopyKind(u8 facts, u8 flags, bool was_recent, bool gpu_wrote,
                               const std::vector<std::pair<VAddr, VAddr>>& downloads, u64 page,
                               u64 page_bytes) {
    using N = MapTakeNote;
    const bool remapped = facts & N::Remapped, cpu_whole = facts & N::CpuWhole;
    const bool opened = facts & N::OpenedAhead, before = facts & N::Before;
    const bool download_only = !cpu_whole && (flags & N::ReuseDownload) && !remapped &&
                               downloads.size() == 1 && downloads.front().first == page &&
                               downloads.front().second == page + page_bytes;
    const u8 with = u8((!downloads.empty() && !cpu_whole ? 8 : 0) | (download_only ? 16 : 0));
    if (remapped && cpu_whole) return 1;
    if (remapped) return 2 | with;
    if (opened && !was_recent && !before) return 3 | with;
    if ((flags & N::ForceWhole) || !before ||
        ((flags & N::Writeback) && !opened &&
         (!was_recent || (!gpu_wrote && !(flags & N::CompareAll))))) {
        return 4 | with;
    }
    return 5 | with;
}

void NativeRenderer::MapStartWork(MapWorkClock& clock, bool mirror, u64 pages) {
    clock.n = this;
    clock.mirror = mirror;
    clock.pages = pages;
    clock.rendering = Ctx().stream.rendering; // the page work ends it
    clock.start = std::chrono::steady_clock::now();
}

void NativeRenderer::MapPageWorkDone(const MapWorkClock& clock) {
    MapBooks& b = Map();
    const u32 m = clock.mirror ? 1 : 0;
    MapBooks::Add(b.works[m]);
    MapBooks::Add(b.work_pages[m], clock.pages);
    MapBooks::Add(b.work_bytes[m], clock.bytes);
    MapBooks::Add(b.work_ns[m], MapNs(clock.start));
    if (clock.rendering) MapBooks::Add(b.work_ended[m]);
}

void NativeRenderer::MapChangeSlow(MapChange change, VAddr begin, VAddr end, u64 count) {
    MapBooks& b = Map();
    MapBooks::Add(b.changes[change][MapBooks::Thread()], count);
    if (change <= MapMirrorReplaced && change != MapRegionTakenIn) {
        b.Log(change, begin, end, MapBooks::Writer());
    }
}

void NativeRenderer::MapCountMarks(MapBook book, bool set, u64 pages) {
    MapBooks::Add(Map().marks[book][set ? 1 : 0][MapBooks::Thread()], pages);
}

void NativeRenderer::MapStampPage(MapBook book, VAddr page, bool changed) {
    Map().Stamp(book, page, MapBooks::Writer(), changed);
}

u64 NativeRenderer::MapSeq() {
    return Map().seq.fetch_add(1, std::memory_order_relaxed) + 1;
}

void NativeRenderer::MapEmit(std::shared_ptr<MapEvent> event) {
    MapBooks& b = Map();
    if (event->seq == 0) event->seq = MapSeq();
    Stream* const s = t_ctx ? &t_ctx->stream : nullptr;
    CommandRing* const ring = s && s->list ? s->cmd.Ring() : nullptr;
    if (ring && (ring == a_ring.get() || ring == b_ring.get())) {
        MapBooks::Add(b.events_marked);
        const u64 before = ring->Recorded();
        ring->RecordMarker([books = &b, e = std::move(event)](Scheduler&) { books->Run(e); });
        // PERF-SGT-447: a marker is no command; a full barrier right before it is still the last.
        if (s->full_barrier_ring == ring && s->full_barrier_mark == before) {
            s->full_barrier_mark = ring->Recorded();
        }
        return;
    }
    // No owner's ring here (another thread, or no list open): met before the next marker
    // numbered after it.
    if (event->kind == MapEvent::Take) MapBooks::Add(b.takes_no_ring);
    MapBooks::Add(b.events_queued);
    std::scoped_lock lock{b.queue_mutex};
    if (b.queued.size() >= (size_t{1} << 20)) {
        MapBooks::Add(b.queue_dropped);
        return;
    }
    const u64 key = event->seq;
    b.queued.emplace(key, std::move(event));
}

void NativeRenderer::MapPagesSet(MapBook book, std::vector<VAddr>&& pages) {
    if (pages.empty()) return;
    MapBooks& b = Map();
    const MapWriter w = MapBooks::Writer();
    for (const VAddr page : pages) b.Stamp(book, page, w, true);
    MapCountMarks(book, true, pages.size());
    auto e = std::make_shared<MapEvent>();
    e->kind = MapEvent::Set;
    e->book = book;
    e->pages = std::move(pages);
    MapEmit(std::move(e));
}

void NativeRenderer::MapPagesCleared(MapBook book, std::vector<VAddr>&& pages) {
    if (pages.empty()) return;
    MapBooks& b = Map();
    const MapWriter w = MapBooks::Writer();
    for (const VAddr page : pages) b.Stamp(book, page, w, true);
    MapCountMarks(book, false, pages.size());
    auto e = std::make_shared<MapEvent>();
    e->kind = MapEvent::Clear;
    e->book = book;
    e->pages = std::move(pages);
    MapEmit(std::move(e));
}

void NativeRenderer::MapRangeCleared(MapBook book, VAddr begin, VAddr end) {
    if (begin >= end) return;
    MapBooks& b = Map();
    MapBooks::Add(b.range_clears[book]);
    if ((end - begin) / 4096 <= MapStampCap) {
        const MapWriter w = MapBooks::Writer();
        for (VAddr page = begin & ~VAddr{0xfff}; page < end; page += 4096) b.Stamp(book, page, w, true);
    }
    auto e = std::make_shared<MapEvent>();
    e->kind = MapEvent::Range;
    e->book = book;
    e->a = begin;
    e->b = end;
    MapEmit(std::move(e));
}

void NativeRenderer::MapDownloadsSet(std::vector<std::array<VAddr, 3>>&& marks) {
    if (marks.empty()) return;
    MapBooks& b = Map();
    const MapWriter w = MapBooks::Writer();
    for (const auto& mark : marks) b.Stamp(MapDownloads, mark[0], w, true);
    MapCountMarks(MapDownloads, true, marks.size());
    auto e = std::make_shared<MapEvent>();
    e->kind = MapEvent::Downloads;
    e->marks = std::move(marks);
    MapEmit(std::move(e));
}

void NativeRenderer::MapTakeDone(std::unique_ptr<MapTakeNote> note) {
    auto e = std::make_shared<MapEvent>();
    e->kind = MapEvent::Take;
    e->seq = note->decide_seq;
    e->take = std::move(note);
    MapEmit(std::move(e));
}

// FEAT-SGT-079 (SHADGT_RECORDER_B_DOWNSTREAM=9, S9): page tickets. The recorder keeps the
// order-free work of a page take (the pages it claims from the live list, the re-arm, the bytes
// read into upload memory, the FIX-173 snapshot and changed runs, the imports planned) and
// leaves a slot where it recorded the copies; the sequencer, meeting the slot in replay order,
// copies the pages its own dirty book has due, by the kind its own books give (TakeReal). Its
// books are the map shadow's, fed by markers in the owners' rings (and events queued by seq).
bool NativeRenderer::S9Here() {
    if (!map_count || !t_ctx || !S9()) {
        return false;
    }
    Stream& s = t_ctx->stream;
    if (&Ctx().stream != &s || !s.list) {
        return false;
    }
    CommandRing* const ring = s.cmd.Ring();
    return ring && (ring == a_ring.get() || ring == b_ring.get());
}

void NativeRenderer::S9Slot(Stream& s, std::unique_ptr<MapTakeNote> note,
                            std::chrono::steady_clock::time_point start) {
    MapBooks& b = Map();
    const u32 m = note->mirror ? 1 : 0;
    note->real = true;
    note->recorder_ns = MapNs(start);
    MapBooks::Add(b.s9_tickets[m]);
    MapBooks::Add(b.s9_ticket_pages[m], note->pages.size());
    MapBooks::Add(b.s9_ticket_bytes[m], note->bytes_read);
    MapBooks::Add(b.s9_recorder_ns[m], note->recorder_ns);
    auto e = std::make_shared<MapEvent>();
    e->kind = MapEvent::Take;
    e->seq = note->decide_seq;
    e->take = std::move(note);
    MapBooks::Add(b.events_marked);
    // A command, not a marker: the copies are recorded here (the last full barrier stays where
    // it is, so a barrier after the slot is not taken as redundant).
    s.cmd.Run([books = &b, e = std::move(e)](vk::CommandBuffer cmd) { books->Run(e, cmd); });
}

void NativeRenderer::S9Use(bool mirror, VAddr begin, VAddr end) {
    if (begin >= end || !S9Here()) {
        return;
    }
    auto e = std::make_shared<MapEvent>();
    e->kind = MapEvent::Use;
    e->book = mirror ? MapMirrorDirty : MapRegionDirty;
    e->a = begin;
    e->b = end;
    MapEmit(std::move(e));
}

void NativeRenderer::S9Left(bool mirror, u32 /*reason*/) {
    MapBooks::Add(Map().s9_left[mirror ? 1 : 0]);
}

void NativeRenderer::ReportS9() {
    MapBooks& b = Map();
    using B = MapBooks;
    const auto two = [](B::Counter& region, B::Counter& mirror) {
        return fmt::format("{}/{}", B::Take(region), B::Take(mirror));
    };
    const std::string slots = two(b.s9_slots[0], b.s9_slots[1]);
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 downstream S9 in 10 s (region/mirror): tickets written {} ({} pages, {} "
                "KiB read, recorder {} us); slots the sequencer ran {}: at the ticket's own slot {}, at an "
                "earlier slot 0 (none: no user slots at this level), later 0 (a slot places only its own "
                "ticket), slots that copied nothing {} (must be 0); pages copied {} ({} KiB); page set "
                "differs (no earlier slot exists at this level, so a skip is a lost copy): ticket pages its "
                "book had not due {} (must be 0); region pages decided {}: copy kind differs from the recorder's old choice {} "
                "(must be 0 in turn), the model on the live books differs {} (must be 0), the recorder's "
                "choice used (the ticket lacked the material for the sequencer's) {} (must be 0), runs "
                "the sequencer found {}, pages with downloads copied {}; checks: pages its book had due "
                "but not in the ticket {} (must be 0), users replayed before a page copy they needed "
                "{} of {} checked (must be 0), copied twice {} (must be 0); works still done by a "
                "recorder (no owner's ring) {}; render passes no longer broken 0 (the slot stays "
                "outside the pass); sequencer placing {} us",
                two(b.s9_tickets[0], b.s9_tickets[1]), two(b.s9_ticket_pages[0], b.s9_ticket_pages[1]),
                fmt::format("{}/{}", B::Take(b.s9_ticket_bytes[0]) >> 10, B::Take(b.s9_ticket_bytes[1]) >> 10),
                fmt::format("{}/{}", B::Take(b.s9_recorder_ns[0]) / 1000, B::Take(b.s9_recorder_ns[1]) / 1000),
                slots, slots, two(b.s9_empty[0], b.s9_empty[1]),
                two(b.s9_pages[0], b.s9_pages[1]),
                fmt::format("{}/{}", B::Take(b.s9_bytes[0]) >> 10, B::Take(b.s9_bytes[1]) >> 10),
                two(b.s9_skipped[0], b.s9_skipped[1]), B::Take(b.s9_kind_pages), B::Take(b.s9_kind_differs),
                B::Take(b.s9_model_differs), B::Take(b.s9_fallback), B::Take(b.s9_runs_here),
                B::Take(b.s9_download_pages), two(b.s9_missing[0], b.s9_missing[1]),
                two(b.s9_use_early[0], b.s9_use_early[1]), two(b.s9_uses[0], b.s9_uses[1]),
                two(b.s9_twice[0], b.s9_twice[1]), two(b.s9_left[0], b.s9_left[1]), B::Take(b.s9_ns) / 1000);
}

void NativeRenderer::MapReadStructureSlow(VAddr begin, VAddr end) {
    MapBooks& b = Map();
    if (t_map_pic != MapPicNone) b.PicRead();
    if (const MapReader* r = b.Reader()) b.ReadStructure(*r, begin, end, t_map_use);
}

void NativeRenderer::MapReadPages(MapBook book, VAddr begin, VAddr end, u8 use) {
    MapBooks& b = Map();
    if (t_map_pic != MapPicNone) b.PicRead();
    const MapReader* r = b.Reader();
    if (!r || begin >= end || !b.PageWritten(*r, book)) return;
    u64 n = 0;
    for (VAddr page = begin & ~VAddr{0xfff}; page < end; page += 4096) {
        if (++n > MapReadCap) {
            MapBooks::Add(b.reads_clipped);
            break;
        }
        b.ReadPage(*r, book, page, use);
    }
}

void NativeRenderer::MapLookupSlow() {
    if (t_map_pic != MapPicNone) Map().PicRead();
}

void NativeRenderer::MapListCheck(Stream& s, bool opened, u64 number) {
    // A list: from the Begin() that opens it to its end; its jobs are those stamped at each
    // Begin() while it is open (work recorded with no Begin() is not seen).
    MapBooks& b = Map();
    using Pipe = AmdGpu::DrawPipe;
    if (opened) {
        s.map_list = 0;
        MapBooks::Add(b.lists);
    }
    if (Pipe::JobItem()) {
        MapBooks::Add(b.item_stamps); // a leave or end item carries the next job's number
        return;
    }
    const auto once = [&](u8 bit, MapBooks::Counter& c) {
        if (!(s.map_list & bit)) {
            s.map_list |= bit;
            MapBooks::Add(c);
        }
    };
    if (number == 0) {
        once(1, b.lists_no_job);
        return;
    }
    if ((ContextIndex() != 0) != (MapDealOwner(number) != 0)) once(8, b.lists_owner);
    if (opened || s.job_first == 0) return;
    if ((Pipe::JobInfoOf(number) >> 8) != (Pipe::JobInfoOf(s.job_first) >> 8)) once(2, b.lists_runs);
    if (SpansOtherOwner(s.job_first, number)) once(4, b.lists_spans);
}

void NativeRenderer::ReportMap() {
    MapBooks& b = Map();
    using B = MapBooks;
    const auto tri = [](B::Tri& t) {
        return fmt::format("{}/{}/{}", B::Take(t[0]), B::Take(t[1]), B::Take(t[2]));
    };
    const auto marks = [&](u8 book) {
        return fmt::format("{} set {} cleared", tri(b.marks[book][1]), tri(b.marks[book][0]));
    };
    const auto work = [&](u32 m) {
        return fmt::format("{} works, {} pages, {} KB, {} us, rendering ended {}", B::Take(b.works[m]),
                           B::Take(b.work_pages[m]), B::Take(b.work_bytes[m]) / 1024,
                           B::Take(b.work_ns[m]) / 1000, B::Take(b.work_ended[m]));
    };
    if (!b.logged) {
        b.logged = true;
        LOG_WARNING(Render_Vulkan,
                    "FEAT-SGT-079: SHADGT_RECORDER_B_MAP=1: the region map is counted only (nothing "
                    "placed or decided by it); the reads checked for running ahead need the ahead "
                    "books (SHADGT_RECORDER_B_LOCKS=1 with _QUEUE=1 and _NUMBERS: {}); the "
                    "sequencer's shadow is met by markers in the owners' own rings",
                    AmdGpu::DrawPipe::AheadBooksOn() ? "on" : "off");
    }
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 map in 10 s: changes (recorder in a job/recorder outside one/other "
                "thread): regions made {}, grown {}, merged {}, taken in {}, split 0 (none: a drop "
                "takes whole regions), dropped {}; mirrors made {}, dropped {}, dropped CPU-written "
                "{}, evicted cold {}, replaced {}; pending mirrors queued {}, queued again {}, taken "
                "at list starts {}; page marks (pages): region dirty {}, mirror dirty {}, cpu_pages "
                "{}, gpu_pages {}, downloaded_ranges {}; whole ranges cleared {}/{}/{}/{}/{}; page "
                "works: region {}; mirror {}; lists {}: holding more than one run {}, spanning "
                "another owner's jobs {}, with a job of another owner {} (all three must be 0), "
                "with work outside a job {}, item stamps {}; map reads (direct/via uploads/via "
                "flush): source copies {} in {} works, rewrites {} in {} works",
                tri(b.changes[MapRegionMade]), tri(b.changes[MapRegionGrown]),
                tri(b.changes[MapRegionMerged]), tri(b.changes[MapRegionTakenIn]),
                tri(b.changes[MapRegionDropped]), tri(b.changes[MapMirrorMade]),
                tri(b.changes[MapMirrorDropped]), tri(b.changes[MapMirrorDroppedCpu]),
                tri(b.changes[MapMirrorEvicted]), tri(b.changes[MapMirrorReplaced]),
                tri(b.changes[MapPendingQueued]), tri(b.changes[MapPendingRequeued]),
                tri(b.changes[MapPendingTaken]), marks(MapRegionDirty), marks(MapMirrorDirty),
                marks(MapCpuPages), marks(MapGpuPages), marks(MapDownloads),
                B::Take(b.range_clears[MapRegionDirty]), B::Take(b.range_clears[MapMirrorDirty]),
                B::Take(b.range_clears[MapCpuPages]), B::Take(b.range_clears[MapGpuPages]),
                B::Take(b.range_clears[MapDownloads]), work(0), work(1), B::Take(b.lists),
                B::Take(b.lists_runs), B::Take(b.lists_spans), B::Take(b.lists_owner),
                B::Take(b.lists_no_job), B::Take(b.item_stamps), tri(b.pic_reads[MapPicSources]),
                B::Take(b.pic_works[MapPicSources]), tri(b.pic_reads[MapPicRewrite]),
                B::Take(b.pic_works[MapPicRewrite]));

    // Reads by jobs that could start ahead: [upper bound]/[sampled] for each figure.
    std::array<std::array<u64, MapBooksAll>, 2> distinct_reads{}, distinct_writes{};
    u64 distinct_over = B::Take(b.distinct_over);
    {
        std::scoped_lock lock{b.distinct_mutex};
        for (u32 d = 0; d < 2; ++d) {
            for (const u64 key : b.read_keys[d]) ++distinct_reads[d][std::min<u64>(key >> 56, MapBooksAll - 1)];
            for (const u64 key : b.write_keys[d]) ++distinct_writes[d][std::min<u64>(key >> 56, MapBooksAll - 1)];
            b.read_keys[d].clear();
            b.write_keys[d].clear();
        }
    }
    std::array<std::array<std::array<std::array<u64, 4>, 3>, MapBooksAll>, 2> reads{};
    std::array<std::array<u64, MapBooksAll>, 2> converse{};
    for (u32 d = 0; d < 2; ++d) {
        for (u32 k = 0; k < MapBooksAll; ++k) {
            converse[d][k] = B::Take(b.converse[d][k]);
            for (u32 u = 0; u < 3; ++u) {
                for (u32 rep = 0; rep < 4; ++rep) reads[d][k][u][rep] = B::Take(b.reads[d][k][u][rep]);
            }
        }
    }
    const auto sum = [&](u32 d, u32 book_from, u32 book_to, u32 use_from, u32 use_to, u32 rep_from,
                         u32 rep_to) {
        u64 n = 0;
        for (u32 k = book_from; k < book_to; ++k)
            for (u32 u = use_from; u < use_to; ++u)
                for (u32 rep = rep_from; rep < rep_to; ++rep) n += reads[d][k][u][rep];
        return n;
    };
    static constexpr std::array<const char*, MapBooksAll> book_names{
        "region pages", "mirror pages", "cpu_pages", "gpu_pages", "downloaded_ranges", "regions",
        "mirrors"};
    std::string by_book, by_writes;
    for (u32 k = 0; k < MapBooksAll; ++k) {
        by_book += fmt::format("{}{} {}/{} ({}/{})", k ? ", " : "", book_names[k],
                               sum(0, k, k + 1, 0, 3, 0, 4), sum(1, k, k + 1, 0, 3, 0, 4),
                               distinct_reads[0][k], distinct_reads[1][k]);
        by_writes += fmt::format("{}{} {}/{} ({}/{})", k ? ", " : "", book_names[k], converse[0][k],
                                 converse[1][k], distinct_writes[0][k], distinct_writes[1][k]);
    }
    const auto both = [&](u32 use_from, u32 use_to, u32 rep_from, u32 rep_to) {
        return fmt::format("{}/{}", sum(0, 0, MapBooksAll, use_from, use_to, rep_from, rep_to),
                           sum(1, 0, MapBooksAll, use_from, use_to, rep_from, rep_to));
    };
    const auto both_s = [&](u32 rep) { // structure reads only, by repair
        return fmt::format("{}/{}", sum(0, MapRegions, MapBooksAll, 0, 2, rep, rep + 1),
                           sum(1, MapRegions, MapBooksAll, 0, 2, rep, rep + 1));
    };
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 map in 10 s: ahead and the sequencer's shadow: jobs that could start "
                "ahead and read the map {}/{} (first/second owner), {} with no run-start sample; "
                "reads checked {}/{}, clipped at {} pages {}; reads meeting an entry last written by "
                "another owner's lower job after the reader's anchor / and not recorded at the "
                "run's start (events (distinct entries)): {}; by use: value {}, shape {}, books {}; "
                "repair for value and shape reads: none needed {}, a copy between lists {}, not "
                "repairable (a make merging with another owner's make of other extents) {};of them structure: none {}, copy "
                "{}, not repairable {}; writes such a read met (events (distinct)): {}; distinct "
                "books full {}. Shadow: changes by marker {}, queued {} (met {}, dropped {}), a "
                "marker met after one numbered later {} (must be 0); region takes {} ({} pages, {} "
                "with no ring): page set differs {} (must be 0; pages it would skip {}, add {}), "
                "slots that would skip {}, copy kind differs {} of {} pages (must be 0), the model "
                "on the live books differs {} (must be 0); mirror takes {} ({} pages): page set "
                "differs {} (skip {}, add {}), slots that would skip {}; sequencer time {} us",
                B::Take(b.jobs_checked[0]), B::Take(b.jobs_checked[1]), B::Take(b.jobs_unsampled),
                B::Take(b.reads_checked[0]), B::Take(b.reads_checked[1]), MapReadCap,
                B::Take(b.reads_clipped), by_book, both(0, 1, 0, 4), both(1, 2, 0, 4),
                both(2, 3, 0, 4), both(0, 2, 0, 1), both(0, 2, 1, 2), both(0, 2, 2, 3), both_s(0),
                both_s(1), both_s(2), by_writes, distinct_over, B::Take(b.events_marked),
                B::Take(b.events_queued), B::Take(b.queued_applied), B::Take(b.queue_dropped),
                B::Take(b.went_back), B::Take(b.takes[0]), B::Take(b.take_pages[0]),
                B::Take(b.takes_no_ring), B::Take(b.set_differs[0]), B::Take(b.would_skip[0]),
                B::Take(b.would_add[0]), B::Take(b.slot_skips[0]), B::Take(b.kind_differs),
                B::Take(b.kind_pages), B::Take(b.model_differs), B::Take(b.takes[1]),
                B::Take(b.take_pages[1]), B::Take(b.set_differs[1]), B::Take(b.would_skip[1]),
                B::Take(b.would_add[1]), B::Take(b.slot_skips[1]), B::Take(b.shadow_ns) / 1000);
}

} // namespace Vulkan
