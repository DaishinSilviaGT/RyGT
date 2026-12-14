// REFACTOR-SGT-308: NativeRenderer's splices and display lookup, moved from vk_rasterizer_native.cpp.
#include <boost/container/small_vector.hpp>

#include "video_core/renderer_vulkan/vk_rasterizer_native_internal.h"

namespace Vulkan {

bool RytyGt7RaceHookInstalled();
u32 RytyGt7MenuWidth(u32 registered_width, u32 registered_height);
u32 RytyGt7MenuHeight(u32 registered_width, u32 registered_height); // FEAT-SGT-243
static bool Gt7TitlePageAfter(u64 finished) {
    if (!Gt7WideMenusNow()) {
        return false;
    }
    if (g_gt7_title_frame == ~0ull) {
        return finished < 5400;
    }
    return g_gt7_title_frame + 2 >= finished;
}

void NativeRenderer::StampJob(Stream& s) {
    CtxCheck(3);
    const u64 number = AmdGpu::DrawPipe::JobNumber();
    const u64 chunk = AmdGpu::DrawPipe::JobChunk();
    if (number != 0 && number != s.job_last) {
        if (const u32 work = AmdGpu::DrawPipe::JobWork(); work == 1 || work == 2) {
            const bool in_second = ContextIndex() != 0;
            if ((work == 2) != in_second) {
                order_draws_elsewhere[in_second].fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    if (!s.list) {
        if (MarksOn() && &s == &Ctx().stream) {
            marks.open_tick[ContextIndex()].store(
                r.scheduler.CurrentTick(), std::memory_order_relaxed);
        }
        if (MergeFollowOn()) { // this thread's list is open: its mark stays where it is
            AmdGpu::DrawPipe::SetOwnerListOpen(ContextIndex() != 0, true);
        }
        if (map_count) MapListCheck(s, true, number); // FEAT-SGT-079 (SHADGT_RECORDER_B_MAP=1)
        s.job_first = s.job_last = number;
        s.chunk_first = s.chunk_last = chunk;
    } else if (number != 0) {
        if (number != s.job_last && gate_mode.load(std::memory_order_relaxed) != 0) {
            GateSpan(s, number); // FEAT-SGT-079
        }
        if (map_count && number != s.job_last) MapListCheck(s, false, number); // FEAT-SGT-079
        if (s.job_first == 0) {
            s.job_first = number;
            s.chunk_first = chunk;
        }
        s.job_last = number;
        s.chunk_last = chunk;
    }
    if (number > order_highest_job.load(std::memory_order_relaxed)) {
        order_highest_job.store(number, std::memory_order_relaxed);
    }
}

u64 NativeRenderer::ListMark(u64 tick) {
    Scheduler::MergeFollow& f = merge_follow;
    if (!ListMarksOn() || !f.stamps[0].signal) {
        return tick;
    }
    std::array<u64, 2> need{};
    for (u32 context = 0; context < 2; ++context) {
        const RecordContext* ctx = context == 0 ? &main_record_context
                                   : b_record_context ? &*b_record_context : nullptr;
        if (!ctx) {
            continue;
        }
        // What it has published, then what it has open: a list begun after this cannot bind
        // the object.
        const u64 published = f.queue[context].head.load(std::memory_order_acquire);
        const u64 open = u64(bool(ctx->stream.list)) + u64(bool(ctx->hud_stream.list)) +
                         u64(bool(ctx->hud_black_stream.list));
        if (open != 0) {
            need[context] = published + open;
        }
    }
    ListMarks& k = list_marks;
    if (need[0] == 0 && need[1] == 0) {
        k.plain.fetch_add(1, std::memory_order_relaxed);
        return tick;
    }
    std::scoped_lock lock{k.mutex};
    const ListMarks::Entry& last = k.table[(k.next - 1) & (ListMarks::Size - 1)];
    if (last.id == k.next - 1 && last.tick == tick && last.need == need) {
        k.reused.fetch_add(1, std::memory_order_relaxed);
        return ListMarkBit | last.id;
    }
    k.table[k.next & (ListMarks::Size - 1)] = {k.next, tick, need};
    k.made.fetch_add(1, std::memory_order_relaxed);
    return ListMarkBit | k.next++;
}

bool NativeRenderer::MarkFree(u64 mark, u64 done) {
    if ((mark & ListMarkBit) == 0) {
        return mark <= done;
    }
    ListMarks& k = list_marks;
    const u64 id = mark & ~ListMarkBit;
    u64 tick;
    std::array<u64, 2> need;
    {
        std::scoped_lock lock{k.mutex};
        const ListMarks::Entry& entry = k.table[id & (ListMarks::Size - 1)];
        if (entry.id != id) {
            // Its slot was taken again: free once the GPU has run everything submitted.
            k.wraps.fetch_add(1, std::memory_order_relaxed);
            return r.scheduler.CurrentTick() <= done + 1;
        }
        tick = entry.tick;
        need = entry.need;
    }
    if (tick > done) {
        return false;
    }
    for (u32 context = 0; context < 2; ++context) {
        if (need[context] == 0) {
            continue;
        }
        using Follow = Scheduler::MergeFollow;
        Follow::Stamps& s = merge_follow.stamps[context];
        const u64 stamped = s.stamped.load(std::memory_order_acquire);
        if (stamped < need[context]) {
            k.waits_stamp.fetch_add(1, std::memory_order_relaxed);
            return false; // that list has not reached a submit yet
        }
        // Out of the table: a later list's submit (later, never earlier).
        const u64 at = stamped - need[context] >= Follow::StampSize ? stamped : need[context];
        if (s.signal[at & (Follow::StampSize - 1)].load(std::memory_order_relaxed) > done) {
            k.waits_signal.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    k.freed.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool NativeRenderer::StreamSlot(const Stream& s, u32& owner, u32& slot) const {
    for (u32 o = 0; o < MarkOwners; ++o) { // FEAT-SGT-079: each owner's context by its index
        const RecordContext* c = OwnContext(o);
        if (!c) continue;
        const Stream* streams[MarkStreams] = {&c->stream, &c->hud_stream, &c->hud_black_stream};
        for (u32 i = 0; i < MarkStreams; ++i) {
            if (streams[i] == &s) {
                owner = o;
                slot = i;
                return true;
            }
        }
    }
    return false;
}

void NativeRenderer::NoteListBegun(const Stream& s) {
    u32 owner, slot;
    if (StreamSlot(s, owner, slot)) {
        retire_marks.streams[owner][slot].begun.fetch_add(1, std::memory_order_acq_rel);
    } else {
        retire_marks.untracked.fetch_add(1, std::memory_order_relaxed); // must be 0
    }
}

void NativeRenderer::NoteListPublished(const Stream& s, u64 pos, u64 tick) {
    // FEAT-SGT-079 (S3): written by the thread that publishes (under `mutex`), after the queue's
    // head: a mark that sees this list published sees it in the head too.
    u32 owner, slot;
    if (!StreamSlot(s, owner, slot)) {
        retire_marks.untracked.fetch_add(1, std::memory_order_relaxed); // must be 0
        return;
    }
    if (pos == 0) {
        // Not merged: it is in the submit `tick`; its place stands for "after the lists before".
        pos = merge_follow.queue[owner].head.load(std::memory_order_acquire);
        retire_marks.unmerged.fetch_add(1, std::memory_order_relaxed);
    }
    StreamPublishes& p = retire_marks.streams[owner][slot];
    const u64 n = p.published.load(std::memory_order_relaxed) + 1;
    p.pos[n % PublishRing].store(pos, std::memory_order_relaxed);
    p.tick[n % PublishRing].store(tick, std::memory_order_relaxed);
    p.published.store(n, std::memory_order_release);
}

u64 NativeRenderer::TakeRetireMark() {
    // FEAT-SGT-079 (S3): every list that may still use what is given up now. The streams first,
    // then the heads: a list seen published is in the head; one seen open is waited for.
    RetireMarks& k = retire_marks;
    RetireMarks::Entry e{};
    for (u32 o = 0; o < MarkOwners; ++o) {
        for (u32 i = 0; i < MarkStreams; ++i) {
            StreamPublishes& p = k.streams[o][i];
            const u64 published = p.published.load(std::memory_order_acquire);
            const u64 begun = p.begun.load(std::memory_order_acquire);
            e.open[o][i] = begun > published ? published + 1 : 0;
        }
    }
    for (u32 o = 0; o < MarkOwners; ++o) {
        e.head[o] = merge_follow.queue[o].table ? merge_follow.queue[o].head.load(std::memory_order_acquire) : 0;
    }
    if (ThreadOwner() < 0) k.unowned.fetch_add(1, std::memory_order_relaxed);
    k.objects.fetch_add(1, std::memory_order_relaxed);
    std::scoped_lock lock{k.mutex};
    if (!k.entries.empty() && k.entries.back().head == e.head && k.entries.back().open == e.open) {
        return k.entries.back().id; // the same lists: the same batch
    }
    e.id = k.next++;
    k.entries.push_back(e);
    k.made.fetch_add(1, std::memory_order_relaxed);
    return e.id;
}

void NativeRenderer::ResolveRetireMarks() {
    // FEAT-SGT-079 (S3, the command thread, at a submit): oldest first, a batch is resolved once
    // every list it names has run here and its submit is known; it is freed once the latest of
    // those submits (and its own tick + 2) is done.
    if (KeepsOn()) KeepsSequencerSweep(); // FEAT-SGT-079 (KEEPS): keeps due since their marker
    RetireMarks& k = retire_marks;
    if (k.closed.load(std::memory_order_acquire)) return; // the device frees what is left
    using Follow = Scheduler::MergeFollow;
    const Follow& f = merge_follow;
    boost::container::small_vector<std::pair<u64, u64>, 16> done;
    {
        std::scoped_lock lock{k.mutex};
        while (!k.entries.empty()) {
            const RetireMarks::Entry& e = k.entries.front();
            u64 tick = 0;
            bool ready = true;
            bool early = false;
            const auto need = [&](u32 o, u64 n) {
                u64 signal = 0;
                if (!f.StampedSignal(o, n, signal)) {
                    k.waits_stamp.fetch_add(1, std::memory_order_relaxed);
                    return false;
                }
                // Check (0): a list it names has not been run by this thread yet.
                early = early || f.queue[o].tail.load(std::memory_order_acquire) < n;
                tick = std::max(tick, signal);
                return true;
            };
            for (u32 o = 0; ready && o < MarkOwners; ++o) {
                if (e.head[o] != 0) ready = need(o, e.head[o]);
                for (u32 i = 0; ready && i < MarkStreams; ++i) {
                    const u64 number = e.open[o][i];
                    if (number == 0) continue;
                    const StreamPublishes& p = k.streams[o][i];
                    const u64 published = p.published.load(std::memory_order_acquire);
                    if (published < number) {
                        k.waits_open.fetch_add(1, std::memory_order_relaxed);
                        ready = false;
                        break;
                    }
                    // Out of the ring: a list of that stream published later (its place and
                    // tick are later, never earlier).
                    const u64 at = published - number + 8 >= PublishRing ? published - PublishRing + 8 : number;
                    const u64 pos = p.pos[at % PublishRing].load(std::memory_order_relaxed);
                    tick = std::max(tick, p.tick[at % PublishRing].load(std::memory_order_relaxed));
                    if (pos != 0) ready = need(o, pos);
                }
            }
            if (!ready) break;
            k.early.fetch_add(early, std::memory_order_relaxed);
            k.resolved.fetch_add(1, std::memory_order_relaxed);
            done.emplace_back(e.id, tick);
            k.entries.pop_front();
        }
    }
    for (const auto& [id, tick] : done) device->ResolveRetireMark(id, tick);
}

void NativeRenderer::InstallRetireMarks() {
    // FEAT-SGT-079 (S3): the stamps first (the queues and their stamps are made here).
    {
        std::scoped_lock lock{order_mutex};
        PrepareOrderLocked();
    }
    device->SetRetireMarks([this] { return TakeRetireMark(); });
    LOG_WARNING(Render_Vulkan, "FEAT-SGT-079: S3: objects given up while two contexts record are freed "
                               "once every list that may use them has run and its submit is done");
}

void NativeRenderer::ParkListEnd(u32 owner, u64 pos, u64 allotted, u32 site,
                                 Common::UniqueFunction<void, u64>&& apply) {
    Native::LockTime::Lock lock{mutex, Native::LockTime::SiteLists}; // FEAT-SGT-079 (LOCKTIME)
    parked_ends[owner].push_back({pos, allotted, site, std::move(apply)});
    park_books.parked[site].fetch_add(1, std::memory_order_relaxed);
    park_books.kept.fetch_add(1, std::memory_order_relaxed);
}

void NativeRenderer::ResolveParkedEnds(int owner, bool force) {
    // FEAT-SGT-079 (S3): each owner's in list order; the tick is the submit's that carried the
    // list (never below the one its publisher allotted).
    Native::LockTime::Lock lock{mutex, Native::LockTime::SiteLists}; // FEAT-SGT-079 (LOCKTIME)
    for (u32 o = 0; o < MarkOwners; ++o) {
        if (owner >= 0 && u32(owner) != o) continue;
        auto& q = parked_ends[o];
        while (!q.empty()) {
            ParkedEnd& p = q.front();
            u64 signal = 0;
            if (!merge_follow.StampedSignal(o, p.pos, signal)) {
                if (!force) break;
                park_books.forced.fetch_add(1, std::memory_order_relaxed);
                signal = p.allotted;
            }
            park_books.resolved[p.site].fetch_add(1, std::memory_order_relaxed);
            // Another tick than the publisher's: only a later submit changes what is done.
            park_books.differ[p.site].fetch_add(signal > p.allotted, std::memory_order_relaxed);
            ParkedEnd taken = std::move(p);
            q.pop_front();
            park_books.kept.fetch_sub(1, std::memory_order_relaxed);
            taken.apply(u64{std::max(signal, taken.allotted)});
        }
    }
}

void NativeRenderer::SealTemporalPicturesKeyed(u32 owner, u64 pos, u64 allotted, u32 site) {
    // FEAT-SGT-079 (S3): the unsealed suffix is marked sealed-to-be (nothing later extends it)
    // and gets the tick once the list's submit is known.
    std::vector<const TemporalScratchImage*> sealed;
    for (auto it = temporal.retired.rbegin(); it != temporal.retired.rend() && !it->native_tick; ++it) {
        it->native_tick = PendingSeal;
        sealed.push_back(it->picture.get());
    }
    if (sealed.empty()) return;
    ParkListEnd(owner, pos, allotted, site, [this, sealed = std::move(sealed)](u64 at) {
        for (auto& item : temporal.retired) {
            if (item.native_tick == PendingSeal &&
                std::ranges::find(sealed, item.picture.get()) != sealed.end()) {
                item.native_tick = at;
            }
        }
    });
}

void NativeRenderer::SealTemporalPicturesAfterOwnList(u64 allotted) {
    const u32 owner = ContextIndex();
    const u64 head = owner < MarkOwners ? merge_follow.queue[owner].head.load(std::memory_order_acquire) : 0;
    if (head == 0 || !merge_follow.stamps[owner].signal) {
        SealTemporalPictures(allotted);
        return;
    }
    SealTemporalPicturesKeyed(owner, head, allotted, ParkSealNoList);
}

void NativeRenderer::NoteMarksAtPublish(const Stream& s) {
    u32 context;
    if (&s == &main_record_context.stream) {
        context = 0;
    } else if (b_record_context && &s == &b_record_context->stream) {
        context = 1;
    } else {
        return;
    }
    // The submission that carries this list: the one being made, or the next one.
    const u64 carried = ActiveSubmitSignal() ? ActiveSubmitSignal() : r.scheduler.CurrentTick();
    MarkCheck& k = marks;
    for (u32 site = 0; site < MarkCheck::Sites; ++site) {
        const u64 low = k.low[context][site].exchange(0, std::memory_order_relaxed);
        if (low == 0) {
            continue;
        }
        (low < carried ? k.early : low == carried ? k.exact : k.slack)[site].fetch_add(
            1, std::memory_order_relaxed);
    }
    if (const u64 open = k.open_tick[context].exchange(0, std::memory_order_relaxed); open != 0) {
        k.crossed[std::min<u64>(carried > open ? carried - open : 0, 2)].fetch_add(
            1, std::memory_order_relaxed);
    }
}

void NativeRenderer::NoteMarksSubmit() {
    const u64 signal = ActiveSubmitSignal();
    MarkCheck& k = marks;
    if (signal == 0 || signal == k.last_signal) {
        return;
    }
    k.last_signal = signal;
    {
        SubmitCheck& sc = submit_check;
        const size_t id = std::hash<std::thread::id>{}(std::this_thread::get_id());
        bool found = false;
        for (auto& [thread, n] : sc.threads) {
            if (n == 0 || thread == id) {
                thread = id;
                ++n;
                found = true;
                break;
            }
        }
        sc.threads_more += !found;
    }
    if (AmdGpu::DrawPipe::JobNumber() == 0) {
        ++k.submits_no_job[std::min<u32>(AmdGpu::DrawPipe::JobWhere(), 5)];
        return;
    }
    const u64 chunk = AmdGpu::DrawPipe::JobChunk() + 1;
    if (chunk != k.chunk) {
        if (k.chunk != 0 && k.chunk_submits != 0) {
            ++k.per_chunk[k.chunk_owner][std::min<u64>(k.chunk_submits, 3) - 1];
        }
        k.chunk = chunk;
        k.chunk_owner = AmdGpu::DrawPipe::JobWork() == 2;
        k.chunk_submits = 0;
    }
    ++k.chunk_submits;
}

void NativeRenderer::NoteFenceNumber(bool submits) {
    if (!OrderNumbersOn()) {
        return;
    }
    std::scoped_lock lock{order_mutex};
    OrderNumbers& o = order_numbers;
    const u64 number = AmdGpu::DrawPipe::JobNumber();
    const u64 highest = order_highest_job.load(std::memory_order_relaxed);
    ++o.fences[number ? 0 : std::min<u32>(AmdGpu::DrawPipe::JobWhere(), 5)];
    o.fence_submits += submits;
    o.fences_behind += number != 0 && number < highest;
    o.fences_recorded += number != 0 && number == highest;
}

u64 NativeRenderer::MergeMark(u32 context, const Stream* publishing) const {
    // How many of this owner's jobs are recorded and published: all it finished, or those
    // before the first job of the list it has open.
    const Stream* open = context == 0 ? &main_record_context.stream
                                      : b_record_context ? &b_record_context->stream : nullptr;
    if (open && open != publishing && open->list && open->job_first != 0) {
        return AmdGpu::DrawPipe::OwnerJobsBefore(context, open->job_first);
    }
    return AmdGpu::DrawPipe::OwnerJobsDone(context);
}

void NativeRenderer::MergeRun(u32 published_context, u64 published_seq) {
    MergeShadow& m = order_merge;
    const Stream* publishing = published_context == 0 ? &main_record_context.stream
                               : b_record_context ? &b_record_context->stream : nullptr;
    if (published_seq == ~u64{0}) publishing = nullptr;
    bool ran_published = published_seq == ~u64{0};
    for (;;) {
        auto& a = m.queue[0];
        auto& b = m.queue[1];
        u32 pick;
        if (!a.empty() && !b.empty()) {
            m.ties += a.front().key == b.front().key;
            pick = a.front().key < b.front().key ||
                   (a.front().key == b.front().key && a.front().seq < b.front().seq) ? 0 : 1;
        } else if (!a.empty() || !b.empty()) {
            pick = a.empty() ? 1 : 0;
            if (MergeMark(1 - pick, publishing) < m.queue[pick].front().need) {
                break; // the other owner may still publish a list from before this one
            }
        } else {
            break;
        }
        const MergeShadow::Entry entry = m.queue[pick].front();
        m.queue[pick].pop_front();
        const bool other_older = !m.queue[1 - pick].empty() && m.queue[1 - pick].front().seq < entry.seq;
        ++m.picks;
        m.differs += other_older; // not the next one in the order they were published
        ran_published |= entry.seq == published_seq;
    }
    m.not_ready += !ran_published;
}

void NativeRenderer::PublishOrdered(CommandRing* own, u64 start, u64 end,
                                    const vk::CommandBuffer* list, const Stream* s) {
    std::scoped_lock lock{order_mutex};
    if (s && OrderNumbersOn()) { // counted only: the publish order stays the order
        OrderNumbers& o = order_numbers;
        if (s->job_first == 0) {
            ++o.unnumbered[std::min<u32>(AmdGpu::DrawPipe::JobWhere(), 5)];
        } else if (s->hud) {
            ++o.hud; // held back on purpose: it runs after the scene's list
        } else {
            if (o.last != 0 && s->job_first > o.last) { // what the jobs between two lists are
                for (u64 n = o.last + 1; n < s->job_first && n <= o.last + 64; ++n) {
                    ++o.gap_work[std::min<u64>(AmdGpu::DrawPipe::JobInfoOf(n) & 0xff, 9)];
                }
                if (s->job_first - o.last - 1 > 64) o.gap_more += s->job_first - o.last - 1 - 64;
            }
            if (s->job_first > o.last) {
                ++o.in_order;
                o.skipped += o.last ? s->job_first - o.last - 1 : 0;
            } else if (s->job_first == o.last) {
                ++o.same_job;
            } else {
                ++o.out_of_order;
            }
            o.last = std::max(o.last, s->job_last);
            o.lists_crossing += s->chunk_first != s->chunk_last;
            if (s->chunk_first > o.chunk) {
                o.chunks_one += o.chunk_lists == 1;
                o.chunks_many += o.chunk_lists > 1;
                o.chunks_empty += o.chunk ? s->chunk_first - o.chunk - 1 : 0;
                o.chunk = s->chunk_last;
                o.chunk_lists = 1;
            } else if (s->chunk_first == o.chunk) {
                ++o.chunk_lists;
            } else {
                ++o.chunk_behind;
            }
        }
        // The merge by job number, compared only.
        MergeShadow& m = order_merge;
        const u32 context = own == b_ring.get() ? 1 : 0;
        const u64 first = s->job_first != 0 ? s->job_first : s->job_last;
        const u64 key = std::max(first, m.prev_key[context]);
        m.prev_key[context] = key;
        if (AmdGpu::Liverpool::OnSecondRecorder() != (context == 1)) {
            ++m.cross_thread;
            ++m.cross_place[std::min<u32>(order_place, 2)];
        }
        if (AmdGpu::DrawPipe::JobNumber() == 0) {
            ++m.no_job[std::min<u32>(AmdGpu::DrawPipe::JobWhere(), 5)];
        }
        const u32 other = 1 - context;
        m.overlaps += first != 0 && m.last_last[other] > first && m.last_first[other] <= s->job_last &&
                      m.last_first[other] != 0;
        m.last_first[context] = first;
        m.last_last[context] = std::max(s->job_last, first);
        const u64 seq = m.seq++;
        m.queue[context].push_back({key, AmdGpu::DrawPipe::OwnerJobsBefore(other, first), seq});
        MergeRun(context, seq);
    }
    CommandRing* main_ring = r.scheduler.CommandThreadRing();
    PrepareOrderLocked();
    if (MergeFollowOn()) {
        using Follow = Scheduler::MergeFollow;
        Follow& f = merge_follow;
        if (!order_run_open) {
            // FEAT-SGT-079: the second owner's thread finds no run open (one was opened at the
            // first owner's hand-over, and closed since): it still opens one, counted.
            if (AmdGpu::Liverpool::OnSecondRecorder()) ++second_run_opens;
            OpenMergedRunLocked();
        }
        const u32 context = own == b_ring.get() ? 1 : 0;
        if (Downstream()) { // FEAT-SGT-079: each list is published by its owner's thread
            const int owner = ThreadOwner();
            if (owner < 0) {
                downstream_books.unowned_publish.fetch_add(1, std::memory_order_relaxed);
                downstream_books.unowned_where[AmdGpu::DrawPipe::JobWhere() == 5 ? 0 : 1].fetch_add(
                    1, std::memory_order_relaxed);
            } else if (u32(owner) != context) {
                downstream_books.foreign_publish.fetch_add(1, std::memory_order_relaxed);
            }
        }
        const u64 first = s ? (s->job_first != 0 ? s->job_first : s->job_last) : 0;
        const u64 last = s ? std::max(s->job_last, first) : 0;
        const u64 guess = ActiveSubmitSignal() ? ActiveSubmitSignal() : r.scheduler.CurrentTick();
        if (late_list.held) {
            // FEAT-SGT-079 (late publish test): only one numbered list of the first owner, after
            // the held one's jobs and waiting for them, may go ahead of it; anything else (and a
            // nearly full queue) publishes it first.
            const LateList& l = late_list;
            const bool ahead = context == 0 && !l.passed && first != 0 && first > l.last &&
                               std::max(first, merge_prev_key[0]) > std::max(l.first, merge_prev_key[1]) &&
                               AmdGpu::DrawPipe::OwnerJobsBefore(1, first) > AmdGpu::DrawPipe::OwnerMark(1) &&
                               f.queue[0].head.load(std::memory_order_relaxed) -
                                       f.queue[0].tail.load(std::memory_order_acquire) <
                                   Follow::Size / 2;
            if (ahead) {
                late_list.passed = true;
            } else {
                PublishLateLocked(false);
            }
        } else if (context == 1 && f.strict && LatePublishEvery() != 0 && !ListMarksOn() &&
                   order_place == 1 && first != 0 && s == &b_record_context->stream &&
                   !b_record_context->hud_stream.list && !b_record_context->hud_black_stream.list &&
                   AmdGpu::Liverpool::OnSecondRecorder() && ++late_list.seen % LatePublishEvery() == 0) {
            // FEAT-SGT-079 (late publish test): this hand-over's list is held back. Its owner's
            // mark stays where it is (the list still counts as open), so a later list of the
            // first owner waits for it on the command thread.
            LateList& l = late_list;
            l.held = true;
            l.passed = false;
            l.ring = own;
            l.start = start;
            l.end = end;
            l.list = list;
            l.first = first;
            l.last = last;
            l.guess = guess;
            f.late_state.fetch_add(1, std::memory_order_release);
            AmdGpu::DrawPipe::SetLateListDue(
                u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count()) +
                2'000'000);
            ++order_published;
            return;
        }
        PushMerged(context, own, start, end, list, first, last, guess);
        if (merge_follow.requests_on) {
            // FEAT-SGT-079 (S2): after the list, the tick its publisher allotted it.
            PushRequestLocked(context, Follow::ListEnd, {guess, s ? s->commands : 0, 0}, last);
        }
        // The list is in the queue: this owner's mark may move again (unless it has another
        // list open).
        const Stream& open = context ? b_record_context->stream : main_record_context.stream;
        AmdGpu::DrawPipe::SetOwnerListOpen(context, &open != s && open.list != nullptr);
        ++order_published;
        return;
    }
    if (!order_run_open) {
        // One entry on the main ring: from here the command thread follows the numbers.
        const u64 from = order_next;
        // A hook left from a run that was closed some other way would fire inside this very
        // record and come back here for the lock this thread holds.
        main_ring->SetBeforeEmit(nullptr, nullptr);
        main_ring->RecordControl([this, from](Scheduler& scheduler) {
            scheduler.ReplayOrdered(order_table.get(), OrderSize - 1, from, order_consumed, order_waits);
        });
        order_run_open = true;
        ++order_runs;
        main_ring->SetBeforeEmit([](void* self) { static_cast<NativeRenderer*>(self)->CloseOrderedRun(1); },
                                 this);
    }
    if (order_next - order_consumed.load(std::memory_order_acquire) >= OrderSize) {
        ++order_full;
        while (order_next - order_consumed.load(std::memory_order_acquire) >= OrderSize) {
            std::this_thread::yield();
        }
    }
    Scheduler::OrderedChunk& chunk = order_table[order_next & (OrderSize - 1)];
    chunk.ring = own;
    chunk.start = start;
    chunk.end = end;
    chunk.list = list;
    chunk.state.store(1, std::memory_order_release);
    ++order_next;
    ++order_published;
}

void NativeRenderer::PrepareOrderLocked() {
    if (!order_table) {
        order_table = std::make_unique<Scheduler::OrderedChunk[]>(OrderSize);
        LOG_WARNING(Render_Vulkan, "FEAT-SGT-079: the command thread puts the chunks in order by "
                                   "their number; the contexts publish them and write no order");
        r.scheduler.before_command_thread_wait = [this] { CloseOrderedRun(2); };
    }
    if (MergeFollowOn()) {
        using Follow = Scheduler::MergeFollow;
        Follow& f = merge_follow;
        if (!f.stops) {
            f.queue[0].table = std::make_unique<Follow::Entry[]>(Follow::Size);
            f.queue[1].table = std::make_unique<Follow::Entry[]>(Follow::Size);
            f.stops = std::make_unique<Follow::Stop[]>(Follow::Size);
            if (ListMarksOn()) {
                list_marks.table = std::make_unique<ListMarks::Entry[]>(ListMarks::Size);
                f.stamps[1].signal = std::make_unique<std::atomic<u64>[]>(Follow::StampSize);
                f.stamps[0].signal = std::make_unique<std::atomic<u64>[]>(Follow::StampSize);
                r.scheduler.follow_stamps = &f;
                LOG_WARNING(Render_Vulkan, "FEAT-SGT-079: free marks name each context's open lists; "
                                           "the command thread notes the submit that carries each list");
            }
            LOG_WARNING(Render_Vulkan, "FEAT-SGT-079: the command thread makes the order from the "
                                       "job numbers (two queues, one per context)");
            if (DownstreamLevel() >= 2 && Downstream()) {
                // FEAT-SGT-079 (S2): each owner's request queue beside its lists.
                for (auto& q : f.requests) q.table = std::make_unique<Follow::Request[]>(Follow::Size);
                f.requests_on = true;
                r.scheduler.follow_requests = &f;
                LOG_WARNING(Render_Vulkan, "FEAT-SGT-079: requests (S2): each owner writes requests beside "
                                           "its lists; the command thread does them in job order");
            }
            if (S3()) {
                // FEAT-SGT-079 (S3): the command thread notes the submit that carries each list,
                // resolves retire marks there, and decides the feed again as a shadow.
                if (!f.stamps[0].signal) {
                    for (auto& s : f.stamps) s.signal = std::make_unique<std::atomic<u64>[]>(Follow::StampSize);
                }
                r.scheduler.follow_stamps = &f;
                f.on_stamp = [this] { ResolveRetireMarks(); };
                f.feed_min = FeedGpuMin();
                LOG_WARNING(Render_Vulkan, "FEAT-SGT-079: S3: objects given up wait for the lists that may "
                                           "use them, list ends for the submit that carried the list; the "
                                           "command thread resolves both from its submits");
            }
            if (S4() && f.feed_min != 0) {
                // FEAT-SGT-079 (S4): the command thread makes the GPU feed.
                r.scheduler.EnableCommandThreadFeeds(f, r.buffer_cache.ArenaBindsQueued(),
                                                     r.buffer_cache.ArenaBoundValue(),
                                                     r.buffer_cache.ArenaSemaphore());
                LOG_WARNING(Render_Vulkan, "FEAT-SGT-079: S4: the command thread feeds the GPU, at the first "
                                           "owner's hand-overs, from what it submitted itself; no recorder "
                                           "submits there");
            }
            if (S5()) InstallS5(); // FEAT-SGT-079 (S5): before the first run
            // FEAT-SGT-079 (SHADGT_RECORDER_B_FOLLOW=1): set before the first run is recorded.
            if (const char* env = std::getenv("SHADGT_RECORDER_B_FOLLOW"); env && env[0] == '1') {
                f.strict = true;
                LOG_WARNING(Render_Vulkan, "FEAT-SGT-079: the command thread follows the job numbers "
                                           "and waits up to 50 ms for the next job's list");
                if (LatePublishEvery() != 0) {
                    LOG_WARNING(Render_Vulkan, "FEAT-SGT-079: one in {} of the second thread's hand-over lists "
                                               "is published late (test){}", LatePublishEvery(),
                                ListMarksOn() ? "; off: not with SHADGT_RECORDER_B_MARKS=2" : "");
                }
            }
        }
    }
}

void NativeRenderer::OpenMergedRunLocked() {
    using Follow = Scheduler::MergeFollow;
    Follow& f = merge_follow;
    CommandRing* main_ring = r.scheduler.CommandThreadRing();
    main_ring->SetBeforeEmit(nullptr, nullptr);
    while (merge_run - f.runs_done.load(std::memory_order_acquire) >= Follow::Size) {
        std::this_thread::yield();
    }
    const u64 run = merge_run;
    f.stops[run & (Follow::Size - 1)].opened_ns.store( // FEAT-SGT-079 (S3): requests' waits from here
        S3() ? u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                       .count())
             : 0,
        std::memory_order_relaxed);
    f.stops[run & (Follow::Size - 1)].set.store(0, std::memory_order_release);
    main_ring->RecordControl([this, run](Scheduler& scheduler) {
        scheduler.ReplayMerged(merge_follow, run);
    });
    order_run_open = true;
    ++order_runs;
    main_ring->SetBeforeEmit([](void* self) { static_cast<NativeRenderer*>(self)->CloseOrderedRun(1); },
                             this);
}

void NativeRenderer::OpenRunForSecond() {
    // FEAT-SGT-079 (SHADGT_RECORDER_B_QUEUE=1): the first owner, at its hand-over, opens the run
    // the second owner's lists go into, so the second thread writes nothing on the main ring.
    std::scoped_lock lock{order_mutex};
    if (order_shutdown || !r.scheduler.CommandThreadRing()) return;
    PrepareOrderLocked();
    if (!order_run_open) OpenMergedRunLocked();
}

void NativeRenderer::PushRequestLocked(u32 context, u32 kind, const std::array<u64, 3>& words, u64 key) {
    using Follow = Scheduler::MergeFollow;
    Follow& f = merge_follow;
    auto& d = downstream_books;
    if (!f.requests_on || order_shutdown || !r.scheduler.CommandThreadRing()) {
        d.req_dropped.fetch_add(1, std::memory_order_relaxed); // nothing meets it any more
        return;
    }
    // With no run open it waits in its queue for the next run (it opens none: the second owner
    // writes nothing on the main ring).
    Follow::Requests& q = f.requests[context];
    const u64 at = q.head.load(std::memory_order_relaxed);
    if (at - q.tail.load(std::memory_order_acquire) >= Follow::Size) {
        // The command thread is a whole queue behind: as a full list queue does (counted). With
        // no run open nothing would empty it: one is opened first.
        d.req_full.fetch_add(1, std::memory_order_relaxed);
        if (!order_run_open) {
            if (AmdGpu::Liverpool::OnSecondRecorder()) ++second_run_opens;
            OpenMergedRunLocked();
        }
        while (at - q.tail.load(std::memory_order_acquire) >= Follow::Size) {
            std::this_thread::yield();
        }
    }
    key = std::max({key, q.prev_key, merge_prev_key[context]});
    Follow::Request& request = q.table[at & (Follow::Size - 1)];
    request.sub = key == q.prev_key ? ++q.sub : (q.sub = 0);
    q.prev_key = key;
    request.key = key;
    for (u32 o = 0; o < Follow::Owners; ++o) {
        request.need[o] = o == context ? 0 : AmdGpu::DrawPipe::OwnerJobsBefore(o, key);
    }
    request.anchor = f.queue[context].head.load(std::memory_order_relaxed);
    request.kind = kind;
    request.words = words;
    if ((kind == Follow::HandOver || kind == Follow::FeedPoint) && (words[0] & 64) != 0) {
        // FEAT-SGT-079 (S4): the run it is written in (+ 1; 0: none open), for the command thread.
        request.words[2] = order_run_open ? merge_run + 1 : 0;
    }
    request.written_ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count());
    q.head.store(at + 1, std::memory_order_release);
    d.req_written[std::min<u32>(kind, 7)].fetch_add(1, std::memory_order_relaxed);
}

void NativeRenderer::PushMerged(u32 context, CommandRing* own, u64 start, u64 end,
                                const vk::CommandBuffer* list, u64 first, u64 last, u64 guess) {
    using Follow = Scheduler::MergeFollow;
    Follow& f = merge_follow;
    Follow::Queue& q = f.queue[context];
    const u64 at = q.head.load(std::memory_order_relaxed);
    if (at - q.tail.load(std::memory_order_acquire) >= Follow::Size) {
        ++order_full;
        while (at - q.tail.load(std::memory_order_acquire) >= Follow::Size) {
            std::this_thread::yield();
        }
    }
    Follow::Entry& entry = q.table[at & (Follow::Size - 1)];
    entry.ring = own;
    entry.start = start;
    entry.end = end;
    entry.list = list;
    entry.first = first;
    entry.last = last;
    entry.key = std::max(first, merge_prev_key[context]);
    merge_prev_key[context] = entry.key;
    entry.need = AmdGpu::DrawPipe::OwnerJobsBefore(1 - context, first);
    entry.seq = merge_seq++;
    entry.guess = guess;
    q.head.store(at + 1, std::memory_order_release);
    t_published_pos = at + 1; // FEAT-SGT-079 (S3): its place, for the list's end work
    t_published_owner = context;
}

u32 NativeRenderer::LatePublishEvery() {
    static const u32 every = [] {
        const char* env = std::getenv("SHADGT_RECORDER_B_LATE_PUBLISH");
        return env ? u32(std::strtoul(env, nullptr, 10)) : 0u;
    }();
    return every;
}

void NativeRenderer::PublishLateLocked(bool closing) {
    LateList& l = late_list;
    if (!l.held) {
        return;
    }
    // FEAT-SGT-079 (late publish test): its place in publish order is now, after any list
    // the first owner published meanwhile; then the second owner's mark may move.
    l.held = false;
    PushMerged(1, l.ring, l.start, l.end, l.list, l.first, l.last, l.guess);
    AmdGpu::DrawPipe::SetOwnerListOpen(1, b_record_context->stream.list != nullptr);
    merge_follow.late_state.fetch_add(1, std::memory_order_release);
    AmdGpu::DrawPipe::SetLateListDue(0);
    ++(closing ? l.early : l.published);
}

void NativeRenderer::PublishLateList() {
    std::scoped_lock lock{order_mutex};
    PublishLateLocked(false);
}

void NativeRenderer::NoteClosePosition(u32 trigger, u64 head0, u64 head1) {
    using Pipe = AmdGpu::DrawPipe;
    SubmitCheck& k = submit_check;
    const auto count = [](std::atomic<u64>& v) { v.fetch_add(1, std::memory_order_relaxed); };
    count(k.trigger[ActiveSubmitSignal() != 0 ? 0 : trigger == 1 ? 1 : trigger == 2 ? 2 : 3]);
    // The closer's position: the job it is in, or the last job the recorder took.
    u64 position = Pipe::JobNumber();
    int own = -1;      // the owner whose side is exact
    bool after = false; // the position is after job `position`, not inside it
    if (position != 0) {
        own = Pipe::JobWork() == 2;
        count(k.kind[own]);
    } else {
        const u32 where = Pipe::JobWhere();
        if (where == 5) { // the game-command thread: no rule yet
            count(k.kind[4]);
            count(k.result[3]);
            return;
        }
        count(k.kind[where == 3 ? 3 : 2]);
        own = where == 3 ? -1 : 0;
        position = Pipe::JobsTaken();
        after = true;
        if (position == 0) {
            count(k.result[3]);
            return;
        }
    }
    const u32 position_owner = (Pipe::JobInfoOf(position) & 0xff) == 2;
    const std::array<u64, 2> heads{head0, head1};
    for (u32 context = 0; context < 2; ++context) {
        if (int(context) == own) {
            continue;
        }
        if (heads[context] != 0) {
            const auto& last = merge_follow.queue[context]
                                   .table[(heads[context] - 1) & (Scheduler::MergeFollow::Size - 1)];
            if (last.first == 0) {
                count(k.result[3]);
                continue;
            }
            if (after ? last.first > position : last.first >= position) {
                count(k.result[1]); // a list from after the position is in the run
                continue;
            }
        }
        const u64 need = Pipe::OwnerJobsBefore(context, position) + (after && position_owner == context);
        count(k.result[Pipe::OwnerMark(context) < need ? 2 : 0]);
    }
}

void NativeRenderer::CloseOrderedRun(u32 trigger) {
    std::scoped_lock lock{order_mutex};
    // FEAT-SGT-079 (late publish test): a held list is in the run it would have been in.
    PublishLateLocked(true);
    if (!order_run_open) {
        return;
    }
    if (OrderNumbersOn()) {
        const u64 number = AmdGpu::DrawPipe::JobNumber();
        ++order_numbers.closes[number ? 0 : std::min<u32>(AmdGpu::DrawPipe::JobWhere(), 5)];
        order_numbers.closes_behind +=
            number != 0 && number < order_highest_job.load(std::memory_order_relaxed);
        // The run ends: the merge would have to have run every list by now.
        MergeShadow& m = order_merge;
        MergeRun(0, ~u64{0});
        m.stuck += m.queue[0].size() + m.queue[1].size();
        m.queue[0].clear();
        m.queue[1].clear();
    }
    if (MergeFollowOn()) {
        // The run ends at the lists published so far: later ones belong to the next run.
        Scheduler::MergeFollow& f = merge_follow;
        Scheduler::MergeFollow::Stop& stop = f.stops[merge_run & (Scheduler::MergeFollow::Size - 1)];
        if (SubmitPositionsOn()) {
            NoteClosePosition(trigger, f.queue[0].head.load(std::memory_order_relaxed),
                              f.queue[1].head.load(std::memory_order_relaxed));
        }
        {
            // FEAT-SGT-079 (check): closable when every owner's mark covers its jobs before the
            // highest job published so far. The highest job itself may still be recording: a list
            // ended inside a job (a submit, a splice) is published before the job is done, and the
            // mark counts done jobs only. Its rest goes to a later list of the same owner, after it
            // in job order: in order, counted apart.
            using Pipe = AmdGpu::DrawPipe;
            u64 highest = 0;
            for (const auto& q : f.queue) {
                if (const u64 h = q.head.load(std::memory_order_relaxed); h != 0) {
                    highest = std::max(highest, q.table[(h - 1) & (Scheduler::MergeFollow::Size - 1)].last);
                }
            }
            if (highest != 0) {
                const u32 highest_owner = (Pipe::JobInfoOf(highest) & 0xff) == 2;
                bool short_before = false;
                for (u32 o = 0; o < f.queue.size(); ++o) {
                    short_before |= Pipe::OwnerMark(o) < Pipe::OwnerJobsBefore(o, highest);
                }
                if (short_before) {
                    f.close_short.fetch_add(1, std::memory_order_relaxed);
                } else if (Pipe::OwnerMark(highest_owner) == Pipe::OwnerJobsBefore(highest_owner, highest)) {
                    f.close_in_job.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        stop.at0.store(f.queue[0].head.load(std::memory_order_relaxed), std::memory_order_relaxed);
        stop.at1.store(f.queue[1].head.load(std::memory_order_relaxed), std::memory_order_relaxed);
        for (u32 o = 0; o < Scheduler::MergeFollow::Owners; ++o) {
            stop.rq_at[o].store(f.requests[o].head.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        stop.set.store(1, std::memory_order_release);
        ++merge_run;
        order_run_open = false;
        return;
    }
    // The main ring's hook is left alone (another thread may be here): it finds the run closed.
    while (order_next - order_consumed.load(std::memory_order_acquire) >= OrderSize) {
        std::this_thread::yield();
    }
    order_table[order_next & (OrderSize - 1)].state.store(2, std::memory_order_release);
    ++order_next;
    order_run_open = false;
}

void NativeRenderer::ExecuteList(const CmdBuf& list, const Stream* s) {
    if (s && MarksOn()) {
        NoteMarksAtPublish(*s);
    }
    // FEAT-SGT-079 (S3): where the list went (its merge-queue place, or the submit it is
    // recorded into), noted once it is there.
    struct PublishNote {
        NativeRenderer* n;
        const Stream* s;
        ~PublishNote() {
            if (n) {
                n->NoteListPublished(*s, t_published_pos,
                                     ActiveSubmitSignal() ? ActiveSubmitSignal() : n->r.scheduler.CurrentTick());
            }
        }
    } publish_note{s && S3() ? this : nullptr, s};
    if (publish_note.n) t_published_pos = 0;
    if (CommandRing* own = list.Ring(); own && (own == b_ring.get() || own == a_ring.get())) {
        // FEAT-SGT-079: a context's own ring up to here (the list's commands, its binds'
        // placeholders and its end) goes into the command order first.
        const bool second = own == b_ring.get();
        u64& handed = second ? b_ring_handed : a_ring_handed;
        own->PublishHeld();
        const u64 end = own->Recorded();
        static const bool downstream = [] {
            const char* env = std::getenv("SHADGT_RECORDER_B_RING");
            return env && env[0] == '3';
        }();
        if (downstream && !order_shutdown) {
            PublishOrdered(own, handed, end, list.Slot(), s);
        } else {
            r.scheduler.RecordChunk(own, handed, end);
        }
        own_ring_largest[second] = std::max(own_ring_largest[second], end - handed);
        handed = end;
        if (!downstream || order_shutdown) {
            r.scheduler.CommandBuffer().executeCommandsAfterChunk(list);
        }
        if (a_ring) {
            ++own_ring_chunks[second];
            const auto now = std::chrono::steady_clock::now();
            if (now - own_ring_reported >= std::chrono::seconds{10}) {
                if (own_ring_reported != std::chrono::steady_clock::time_point{}) {
                    LOG_WARNING(Render_Vulkan, "FEAT-SGT-079 own rings in 10 s: {} lists of the first context "
                                               "and {} of the second ordered on the main ring (largest {} and "
                                               "{} KiB of a 32 MiB ring); {} lists still recorded on the main ring",
                                own_ring_chunks[0], own_ring_chunks[1], own_ring_largest[0] >> 10,
                                own_ring_largest[1] >> 10, own_ring_bypassed);
                    if (order_table) {
                        LOG_WARNING(Render_Vulkan, "FEAT-SGT-079 downstream order in 10 s: {} chunks published "
                                                   "in {} runs; the command thread waited for {} of them; the "
                                                   "table was full {} times",
                                    order_published, order_runs,
                                    order_waits.exchange(0, std::memory_order_relaxed), order_full);
                        order_published = order_runs = order_full = 0;
                        if (OrderNumbersOn()) {
                            std::scoped_lock numbers_lock{order_mutex};
                            OrderNumbers& o = order_numbers;
                            const u64 highest = order_highest_job.load(std::memory_order_relaxed);
                            LOG_WARNING(Render_Vulkan,
                                        "FEAT-SGT-079 numbers in 10 s: the job numbers went up by {}; lists "
                                        "published after the one before {}, in the same job as the one before "
                                        "{}, out of order {}, HUD lists (held back on purpose) {}; {} jobs "
                                        "left no list of their own; lists begun outside a job: idle hook {}, "
                                        "urgent {}, another thread {}, between jobs {}",
                                        highest - o.jobs_from, o.in_order, o.same_job, o.out_of_order, o.hud,
                                        o.skipped, o.unnumbered[1], o.unnumbered[2], o.unnumbered[3],
                                        o.unnumbered[4]);
                            LOG_WARNING(Render_Vulkan,
                                        "FEAT-SGT-079 numbers in 10 s: runs closed inside a job {} (of them {} "
                                        "in a job older than one that began a list), idle hook {}, urgent {}, "
                                        "another thread {}, between jobs {}; fences handled inside a job {} "
                                        "(of them {} older than a job that began a list, {} whose own job "
                                        "began a list), idle hook {}, urgent {}, another thread {}, between "
                                        "jobs {}; {} fences submitted at once",
                                        o.closes[0], o.closes_behind, o.closes[1], o.closes[2], o.closes[3],
                                        o.closes[4], o.fences[0], o.fences_behind, o.fences_recorded,
                                        o.fences[1], o.fences[2], o.fences[3], o.fences[4], o.fence_submits);
                            LOG_WARNING(Render_Vulkan,
                                        "FEAT-SGT-079 chunks in 10 s: the command thread's chunk number went up "
                                        "by {}; chunks with one list {}, with more {}, with none {}; lists that "
                                        "cross a chunk boundary {}, lists behind the chunk before {}; draws "
                                        "recorded in the other owner's context: {} of the first owner's, {} of "
                                        "the second owner's; jobs between two lists: draws {} and {}, "
                                        "dispatches {}, label writes {}, copies {}, other records {}, safe "
                                        "records {}, commands from other threads {}, unknown {}, not looked at "
                                        "{}; on the command thread without a job: runs closed {}, fences {}, "
                                        "lists begun {}",
                                        o.chunk - o.chunk_from, o.chunks_one, o.chunks_many, o.chunks_empty,
                                        o.lists_crossing, o.chunk_behind,
                                        order_draws_elsewhere[1].exchange(0, std::memory_order_relaxed),
                                        order_draws_elsewhere[0].exchange(0, std::memory_order_relaxed),
                                        o.gap_work[1], o.gap_work[2], o.gap_work[3], o.gap_work[4],
                                        o.gap_work[5], o.gap_work[6], o.gap_work[7], o.gap_work[8],
                                        o.gap_work[0] + o.gap_work[9], o.gap_more, o.closes[5], o.fences[5],
                                        o.unnumbered[5]);
                            if (MergeFollowOn()) {
                                Scheduler::MergeFollow& f = merge_follow;
                                LOG_WARNING(Render_Vulkan,
                                            "FEAT-SGT-079 merge followed in 10 s: {} lists the command thread "
                                            "ran by job number; run in publish order instead: {} not ready, {} "
                                            "not the next published, {} same key, {} no job number; the other "
                                            "queue changed while it was read {} times; {} lists whose first job "
                                            "is before the last job already run; it waited {} times with both "
                                            "queues empty; waited for the next job's list {} times, timed "
                                            "out {}; published late {} lists, flushed early by a closing "
                                            "path {}",
                                            f.picks.exchange(0, std::memory_order_relaxed),
                                            f.fallback[0].exchange(0, std::memory_order_relaxed),
                                            f.fallback[1].exchange(0, std::memory_order_relaxed),
                                            f.fallback[2].exchange(0, std::memory_order_relaxed),
                                            f.fallback[3].exchange(0, std::memory_order_relaxed),
                                            f.rereads.exchange(0, std::memory_order_relaxed),
                                            f.back.exchange(0, std::memory_order_relaxed),
                                            f.waits.exchange(0, std::memory_order_relaxed),
                                            f.follow_waits.exchange(0, std::memory_order_relaxed),
                                            f.follow_timeouts.exchange(0, std::memory_order_relaxed),
                                            std::exchange(late_list.published, 0),
                                            std::exchange(late_list.early, 0));
                                // FEAT-SGT-079: each 0 when the lists run in job order.
                                LOG_WARNING(Render_Vulkan,
                                            "FEAT-SGT-079 order checks in 10 s (0 in order): {} lists wholly "
                                            "before the last job run, {} holding it; {} lone lists a closed run "
                                            "took while the other owner's mark was short; {} runs closed with an "
                                            "owner's mark short of its jobs before the highest job published "
                                            "(in order, not counted there: {} closed inside that job) (fall-backs "
                                            "to publish order: the merge line above)",
                                            f.back_whole.exchange(0, std::memory_order_relaxed),
                                            f.overlap.exchange(0, std::memory_order_relaxed),
                                            f.closed_short.exchange(0, std::memory_order_relaxed),
                                            f.close_short.exchange(0, std::memory_order_relaxed),
                                            f.close_in_job.exchange(0, std::memory_order_relaxed));
                            }
                            MergeShadow& m = order_merge;
                            LOG_WARNING(Render_Vulkan,
                                        "FEAT-SGT-079 merge in 10 s (compared only): {} lists the merge by job "
                                        "number ran, {} of them not the next one published, {} with the same "
                                        "key in both contexts; {} could not run when they were published, {} "
                                        "still could not when the run closed; {} lists whose jobs overlap the "
                                        "other context's last list; {} published by the other owner's thread; "
                                        "{} second-owner jobs the recorder kept and counted itself",
                                        m.picks, m.differs, m.ties, m.not_ready, m.stuck, m.overlaps,
                                        m.cross_thread, AmdGpu::DrawPipe::TakeOwnerJobsKept());
                            LOG_WARNING(Render_Vulkan,
                                        "FEAT-SGT-079 own lists in 10 s: contexts left early by their own "
                                        "thread: {} for the second owner, {} for the first, {} held back by "
                                        "HUD lists; lists published by the other owner's thread: at an early "
                                        "leave {}, at a late hand-over {}, elsewhere {}; lists published with "
                                        "no job: idle hook {}, urgent {}, another thread {}, between jobs {}, "
                                        "command thread {}",
                                        own_leaves[1], own_leaves[0], own_refused, m.cross_place[1],
                                        m.cross_place[2], m.cross_place[0], m.no_job[1], m.no_job[2],
                                        m.no_job[3], m.no_job[4], m.no_job[5]);
                            own_leaves[0] = own_leaves[1] = own_refused = 0;
                            if (SubmitPositionsOn()) {
                                SubmitCheck& sc = submit_check;
                                const auto take = [](std::atomic<u64>& v) {
                                    return v.exchange(0, std::memory_order_relaxed);
                                };
                                std::array<u64, 4> by_thread{};
                                u64 more = 0;
                                {
                                    Native::LockTime::Lock submit_lock{mutex, Native::LockTime::SiteLists}; // FEAT-SGT-079 (LOCKTIME)
                                    for (u32 n = 0; n < 4; ++n) {
                                        by_thread[n] = sc.threads[n].second;
                                        sc.threads[n].second = 0;
                                    }
                                    more = sc.threads_more;
                                    sc.threads_more = 0;
                                }
                                LOG_WARNING(Render_Vulkan,
                                            "FEAT-SGT-079 run closes in 10 s: inside a submit {}, at another main-"
                                            "ring entry {}, before a wait for the command thread {}, idle or other "
                                            "{}; closed from a first owner's job {}, a second owner's {}, the "
                                            "recorder with no job {}, another thread {}, the command thread {}; "
                                            "the other context's side by job numbers: same as used {}, a list "
                                            "from after the position {}, the owner not there yet {}, no number {}; "
                                            "submits by thread: {} / {} / {} / {} (others {})",
                                            take(sc.trigger[0]), take(sc.trigger[1]), take(sc.trigger[2]),
                                            take(sc.trigger[3]), take(sc.kind[0]), take(sc.kind[1]),
                                            take(sc.kind[2]), take(sc.kind[3]), take(sc.kind[4]),
                                            take(sc.result[0]), take(sc.result[1]), take(sc.result[2]),
                                            take(sc.result[3]), by_thread[0], by_thread[1], by_thread[2],
                                            by_thread[3], more);
                            }
                            if (MarksOn()) {
                                MarkCheck& k = marks;
                                static constexpr std::array<const char*, MarkCheck::Sites> names{
                                    "ahead arena", "dropped sets", "set pools", "sets not stored",
                                    "late-bound sets", "samplers", "image views", "fence writebacks"};
                                std::string text;
                                const auto take = [](std::atomic<u64>& v) {
                                    return v.exchange(0, std::memory_order_relaxed);
                                };
                                for (u32 site = 0; site < MarkCheck::Sites; ++site) {
                                    const u64 made = take(k.made[site]);
                                    const u64 none = take(k.no_list[site]);
                                    const u64 other = take(k.other_open[site]);
                                    const u64 early = take(k.early[site]);
                                    const u64 exact = take(k.exact[site]);
                                    const u64 slack = take(k.slack[site]);
                                    text += fmt::format("{}{}: {} made, {} with no list open, {} with the other "
                                                        "context's list open; lists: {} too early, {} exact, {} "
                                                        "one to spare",
                                                        site ? " | " : "", names[site], made, none, other, early,
                                                        exact, slack);
                                }
                                LOG_WARNING(Render_Vulkan, "FEAT-SGT-079 free marks in 10 s: {}", text);
                                if (ListMarksOn()) {
                                    Scheduler::MergeFollow& f = merge_follow;
                                    ListMarks& lm = list_marks;
                                    LOG_WARNING(Render_Vulkan,
                                                "FEAT-SGT-079 list marks in 10 s: {} marks that name lists ({} "
                                                "more shared one), {} made with no list open; freed {}; checks that "
                                                "waited for a list to reach a submit {}, for that submit to finish "
                                                "after the tick was done {}; table slots taken again {}; lists "
                                                "published but not yet in a submit: first context {}, second {}; "
                                                "lists the command thread ran in the submit the publisher expected "
                                                "{}, in a later one {}, in an earlier one {}",
                                                take(lm.made), take(lm.reused), take(lm.plain), take(lm.freed),
                                                take(lm.waits_stamp), take(lm.waits_signal), take(lm.wraps),
                                                f.queue[0].head.load(std::memory_order_relaxed) -
                                                    f.stamps[0].stamped.load(std::memory_order_relaxed),
                                                f.queue[1].head.load(std::memory_order_relaxed) -
                                                    f.stamps[1].stamped.load(std::memory_order_relaxed),
                                                take(f.guess_same), take(f.guess_later), take(f.guess_earlier));
                                }
                                Native::LockTime::Lock marks_lock{mutex, Native::LockTime::SiteLists}; // FEAT-SGT-079 (LOCKTIME)
                                LOG_WARNING(Render_Vulkan,
                                            "FEAT-SGT-079 submits in 10 s: lists that saw 0 submits while open {}, "
                                            "1 {}, more {}; chunks of the first owner with 1 submit {}, 2 {}, more "
                                            "{}; of the second owner 1 {}, 2 {}, more {}; submits with no job: idle "
                                            "hook {}, urgent {}, another thread {}, between jobs {}, command thread {}",
                                            take(k.crossed[0]), take(k.crossed[1]), take(k.crossed[2]),
                                            k.per_chunk[0][0], k.per_chunk[0][1], k.per_chunk[0][2],
                                            k.per_chunk[1][0], k.per_chunk[1][1], k.per_chunk[1][2],
                                            k.submits_no_job[1], k.submits_no_job[2], k.submits_no_job[3],
                                            k.submits_no_job[4], k.submits_no_job[5]);
                                k.per_chunk = {};
                                k.submits_no_job = {};
                            }
                            m.cross_place = {};
                            m.no_job = {};
                            m.picks = m.differs = m.ties = m.not_ready = m.stuck = m.overlaps = m.cross_thread = 0;
                            const u64 last = o.last, chunk = o.chunk, chunk_lists = o.chunk_lists;
                            o = {};
                            o.last = last;
                            o.chunk = o.chunk_from = chunk;
                            o.chunk_lists = chunk_lists;
                            o.jobs_from = highest;
                        }
                    }
                }
                own_ring_reported = now;
                own_ring_chunks[0] = own_ring_chunks[1] = 0;
                own_ring_largest[0] = own_ring_largest[1] = own_ring_bypassed = 0;
            }
        }
        return;
    }
    own_ring_bypassed += a_ring != nullptr;
    if (MergeFollowOn()) { // a list that goes straight to the main ring is not open any more
        if (merge_follow.late_state.load(std::memory_order_relaxed) & 1) {
            CloseOrderedRun(); // FEAT-SGT-079 (late publish test): the held list first, as its emit would
        }
        AmdGpu::DrawPipe::SetOwnerListOpen(ContextIndex() != 0, false);
    }
    r.scheduler.CommandBuffer().executeCommands(list);
}

void NativeRenderer::Splice(std::source_location where) {
    Native::OrderedTiming::Scope ordered_timing{Native::OrderedTiming::Splice}; // DIAG-SGT-023
    Native::LockTime::Lock lock{mutex, Native::LockTime::SiteLists}; // FEAT-SGT-079 (LOCKTIME)
    CtxCheck(2);
    if (MarksOn() || SubmitPositionsOn()) {
        NoteMarksSubmit();
    }
    AmdGpu::RecorderParts::Scope recorder_part{AmdGpu::RecorderParts::Part::Splices};
    const bool s3 = S3();
    if (s3) ResolveParkedEnds(int(ContextIndex()), false); // FEAT-SGT-079 (S3): earlier lists' ends
    Stream& s = Ctx().stream;
    if (!s.list) {
        if (!temporal.retired.empty() && !Ctx().hud_stream.list && !Ctx().hud_black_stream.list) {
            if (s3) {
                SealTemporalPicturesAfterOwnList(std::max(r.scheduler.CurrentTick(), ActiveSubmitSignal()));
            } else {
                SealTemporalPictures(std::max(r.scheduler.CurrentTick(), ActiveSubmitSignal()));
            }
            CollectTemporalPictures(r.scheduler.GetWorkSemaphore()->KnownGpuTick());
        }
        return;
    }
    if (Downstream()) {
        DrainOwnBinder(); // FEAT-SGT-079: only this context's binder records into its list
    } else {
        DrainBinder(); // FEAT-SGT-022: its jobs use the list's pools and binds
    }
    ReleaseFeedbackHold(s); // PERF-SGT-448: pictures leave the list in GENERAL
    // DIAG-SGT-023: only a splice that ends a list drains (the submit callback after
    // ChunkFlushCheck's own splice finds none open).
    Native::OrderedTiming::NoteSplice(where.line());
    s.upload_incarnation=s.upload_incarnation && s.upload_incarnation!=UINT64_MAX ? s.upload_incarnation+1 : 0;
    const u64 boundary_signal=ActiveSubmitSignal()?ActiveSubmitSignal():r.scheduler.CurrentTick();
    EndRendering();
    GridScratch(nullptr, 0, 0); // PERF-SGT-284: the occlusion block back before the list ends
    if (WbPending()) {
        GlobalBarrier(); // NAT-112: written back in this submission
    }
    if (gate_mode.load(std::memory_order_relaxed) == 2) GateListEnd(); // FEAT-SGT-079
    const bool wrapped = s.wrapped_list != nullptr; // FIX-188: Intel Arc (#65)
    GpuTimeEnd(s, r.scheduler.CurrentTick()); // DIAG-GT7-001
    if (!wrapped) {
        s.list->End();
    }
    r.scheduler.EndRendering();
    if (auto* sidecar=FindParallelRuntime(this); sidecar) {
        const u64 signal=boundary_signal;
        ASSERT_MSG(sidecar->sync_pins.AssignPending(signal),"parallel synchronous pin epoch mismatch");
        sidecar->coordinator->Collect(r.scheduler.GetWorkSemaphore()->KnownGpuTick());
        sidecar->sync_pins.Collect(r.scheduler.GetWorkSemaphore()->KnownGpuTick(),
            [&](auto& callback) noexcept {return Native::Rhi::TryEnqueueCompleted(*device,callback);});
        if(sidecar->coordinator->PendingNodes()) {
#if !defined(NDEBUG)
        const auto parallel_wait_start=std::chrono::steady_clock::now();
#endif

        const bool drained=sidecar->coordinator->Drain(signal,
            [&](Native::Rhi::CommandList* list,Native::Parallel::PassCoordinator::JobPtr,
                Native::Parallel::PassCoordinator::PrefixPtr) noexcept {
                // PERF-GTS-399: a recorder list (raw or ring-recorded) or a worker's raw one.
                r.scheduler.CommandBuffer().executeCommands(StreamCmdOf(*list));
                device->MarkExecuted(list,{timeline.get(),signal});
            });
#if !defined(NDEBUG)
        NATIVE_DIAGNOSTIC(sidecar->drain_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-parallel_wait_start).count());
#endif

        ASSERT_MSG(drained,"parallel node preflight or submission epoch failed");
        }
    }
    if (!wrapped) {
        ExecuteList(s.cmd, &s); // FEAT-SGT-079
    }
    // FEAT-SGT-079 (S3): the list's place in its owner's merge queue (0: not merged, its tick is
    // known here). Its end work below waits for the submit that really carries it.
    const u64 list_pos = s3 && !wrapped ? t_published_pos : 0;
    const u32 list_owner = t_published_owner;
    // PERF-GTS-398: every pass of the list has been recorded: its packets' prepared draws go
    // (at the next draw: a draw that is being recorded may have asked for this splice).
    late_bound_done.insert(late_bound_done.end(), late_bound_prepared.begin(),
                           late_bound_prepared.end());
    late_bound_prepared.clear();
    const u64 tick = r.scheduler.CurrentTick();
    {
        std::optional<Scheduler::ListKeyScope> keyed; // FEAT-SGT-079 (S3)
        if (list_pos != 0) {
            keyed.emplace(list_owner, list_pos);
            park_books.keyed[0].fetch_add(1, std::memory_order_relaxed);
        }
        QueueCpuWritebacks(tick); // FIX-SGT-266: those not already queued ahead of a fence
    }
    GpuTimeCollect(); // DIAG-GT7-001: lists the GPU finished
    SpliceHudStream(tick); // GT7-UW
    // FEAT-SGT-079 (S3): seals and pipeline owners also cover the HUD lists just published.
    const u64 end_pos =
        list_pos != 0 ? std::max(list_pos, merge_follow.queue[list_owner].head.load(std::memory_order_acquire))
                      : 0;
    if (!s.remembered_fill_receipts.empty()) {
        std::optional<Scheduler::ListKeyScope> keyed; // FEAT-SGT-079 (S3)
        if (list_pos != 0) {
            keyed.emplace(list_owner, list_pos);
            park_books.keyed[1].fetch_add(1, std::memory_order_relaxed);
        }
        // Keep the stream owners until queueing succeeds: allocation failure in
        // the scheduler must not retire a receipt for work already enqueued.
        Native::EnqueueRetainedReceipts(s.remembered_fill_receipts, [&](auto receipts) {
            r.scheduler.DeferPriorityOperationAt(std::max(tick, boundary_signal),
                [receipts = std::move(receipts)] {
                    for (const auto& receipt : receipts) receipt->Complete();
                });
        });
    }
    if (!wrapped) {
        if (list_pos != 0) {
            ParkListEnd(list_owner, list_pos, tick, ParkListDone, [this, list = s.list](u64 at) {
                device->MarkExecuted(list, {timeline.get(), at});
            });
        } else {
            device->MarkExecuted(s.list, {timeline.get(), tick});
        }
    }
    const u64 retire_tick = std::max(tick, boundary_signal);
    if (list_pos != 0) {
        SealTemporalPicturesKeyed(list_owner, end_pos, retire_tick, ParkSeal);
        RecordContext* const c = &Ctx();
        ParkListEnd(list_owner, end_pos, retire_tick, ParkPipelines,
                    [c, owners = c->retired_pipeline_owners.TakeActive()](u64 at) mutable {
                        c->retired_pipeline_owners.RetireTaken(std::move(owners), at);
                    });
    } else {
        SealTemporalPictures(retire_tick);
    }
    CollectTemporalPictures(r.scheduler.GetWorkSemaphore()->KnownGpuTick());
    if (list_pos == 0) Ctx().retired_pipeline_owners.Retire(retire_tick);
    for (RecordContext* c : {&main_record_context, b_record_context.get()}) {
        if (c) {
            c->retired_pipeline_owners.Collect(r.scheduler.GetWorkSemaphore()->KnownGpuTick(),
                [&](auto owners) { r.pipeline_cache.ReleaseCompletedPipelineOwners(std::move(owners)); });
        }
    }
    if (list_pos != 0) {
        ParkListEnd(list_owner, list_pos, retire_tick, ParkPlans,
                    [this, sp = &s, leases = std::exchange(s.writeback_plan_leases, {})](u64 at) mutable {
                        if (!retired_writeback_plans.Retire(leases, at)) {
                            // Not kept (no memory): they go with the stream's next list, later.
                            for (auto& lease : leases) sp->writeback_plan_leases.push_back(std::move(lease));
                        }
                    });
    } else {
        retired_writeback_plans.Retire(s.writeback_plan_leases, retire_tick);
    }
    retired_writeback_plans.Collect(r.scheduler.GetWorkSemaphore()->KnownGpuTick());
    if (auto* direct = r.buffer_cache.GetDirectMemory()) {
        std::optional<Scheduler::ListKeyScope> keyed; // FEAT-SGT-079 (S3)
        if (list_pos != 0) {
            keyed.emplace(list_owner, list_pos);
            park_books.keyed[2].fetch_add(1, std::memory_order_relaxed);
        }
        direct->RetireLeasesAfterSplice(s.imported_view_leases, retire_tick);
        direct->ReleaseHeldAfterSplice(retire_tick);
    }
    if (list_pos != 0) {
        std::vector<Chunk> chunks;
        RetireUploadChunks(s.chunks, chunks, s.chunk_used, tick, ChunkSize());
        ParkListEnd(list_owner, list_pos, tick, ParkChunks,
                    [this, chunks = std::move(chunks), pools = std::exchange(s.pools, {})](u64 at) mutable {
                        std::scoped_lock chunk_lock{chunk_mutex};
                        for (auto& chunk : chunks) {
                            chunk.retire_tick = at;
                            retiring_chunks.push_back(std::move(chunk));
                        }
                        for (const auto pool : pools) {
                            retiring_pools.emplace_back(at, pool);
                        }
                    });
    } else {
        std::scoped_lock chunk_lock{chunk_mutex};
        RetireUploadChunks(s.chunks, retiring_chunks, s.chunk_used, tick, ChunkSize());
        for (const auto pool : s.pools) {
            retiring_pools.emplace_back(tick, pool);
        }
    }
    UploadMemoFor(this).Clear(); // bindings expire before upload chunks can be recycled
    if (Ctx().snapshot_upload_memo) Ctx().snapshot_upload_memo->Clear();
    for (auto& upload : s.flat_uploads) {
        upload.bytes.clear();
        upload.binding = {};
    }
    // The last partial standard chunk remains append-only across lists. The
    // immutable binding memo is still cleared above: only unused bytes survive.
    s.descriptor_reserve.Clear(); // never-written spares retire with their pools
    s.descriptor_sets.Clear(); // descriptor pools retire with this list
    if(auto* sidecar=FindParallelRuntime(this);sidecar && sidecar->ahead_context && sidecar->ahead_live) {
        const auto completed=r.scheduler.GetWorkSemaphore()->KnownGpuTick();
        for(auto& flight:sidecar->ahead_flights)if(flight.release) {
            if(!flight.tick) {ASSERT_MSG(flight.lease && flight.lease->lease->MarkUsed(boundary_signal),"ahead descriptor invalid signal");flight.tick=boundary_signal;}
            if(flight.tick<=completed) {flight.lease.reset();if(!Native::Rhi::TryEnqueueCompleted(*device,flight.release))continue;flight.tick=0;--sidecar->ahead_live;}
        }
    }
    s.pools.clear();
    if (list_pos != 0 && !s.pooled_snapshots.empty()) {
        // FEAT-SGT-079 (S3): one the pool does not take is freed by the device (the list is
        // published, so its retire mark names it).
        ParkListEnd(list_owner, list_pos, std::max(tick, boundary_signal), ParkSnapshots,
                    [this, snapshots = std::exchange(s.pooled_snapshots, {})](u64 at) mutable {
                        for (auto& snapshot : snapshots) snapshot_pool.Retire(snapshot, at);
                    });
    }
    for (auto& snapshot : s.pooled_snapshots) {
        if (!snapshot_pool.Retire(snapshot, std::max(tick, boundary_signal)))
            s.keep.push_back(std::move(snapshot));
    }
    s.pooled_snapshots.clear();
    s.keep.clear(); // freed by the device once the GPU ran this list (NAT-107)
    s.gathers.clear(); // PERF-GTS-365: they went with the list
    s.gather_max = 0;
    s.gather_bytes = 0; // FIX-SGT-282
    device->Collect(); // objects the GPU finished with (staging buffers of uploads)
    s.wrapped_list.reset();
    s.list = nullptr;
    s.cmd = CmdBuf{};
    s.rendering = false;
    ++s.serial;        // OPT-015: the list's upload memory retires with it
    ForgetBindings(s); // OPT-014
#if !defined(NDEBUG)
    if(auto* sidecar=FindParallelRuntime(this);sidecar && sidecar->transfer_mode_controller && !sidecar->closing) {
        const auto changed=sidecar->transfer_applied_mode.Apply(sidecar->transfer_mode_controller->Requested(),true);
        if(changed || !sidecar->transfer_mode_initial_logged) {
            sidecar->transfer_mode_initial_logged=true;
            const bool available=sidecar->coordinator->TransferEnabled();
#ifdef _WIN32
            LARGE_INTEGER qpc{},frequency{};SYSTEMTIME utc{};QueryPerformanceCounter(&qpc);QueryPerformanceFrequency(&frequency);GetSystemTime(&utc);
            LOG_INFO(Render_Vulkan,"PARALLEL-TRANSFER-MODE-APPLIED mode={} generation={} signal={} qpc={} frequency={} utc={:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z pool_available={}",
                sidecar->transfer_applied_mode.Enabled() && available,changed?changed->generation:0,boundary_signal,qpc.QuadPart,frequency.QuadPart,
                utc.wYear,utc.wMonth,utc.wDay,utc.wHour,utc.wMinute,utc.wSecond,utc.wMilliseconds,available);
#else
            LOG_INFO(Render_Vulkan,"PARALLEL-TRANSFER-MODE-APPLIED mode={} generation={} signal={} pool_available={}",sidecar->transfer_applied_mode.Enabled() && available,changed?changed->generation:0,boundary_signal,available);
#endif
        }
    }
    if(auto* sidecar=FindParallelRuntime(this);sidecar && sidecar->view_mode_controller && !sidecar->closing) {
        const auto changed=sidecar->view_applied_mode.Apply(sidecar->view_mode_controller->Requested(),true);
        if(changed || !sidecar->view_mode_initial_logged) {
            sidecar->view_mode_initial_logged=true;
#ifdef _WIN32
            LARGE_INTEGER qpc{},frequency{};SYSTEMTIME utc{};
            QueryPerformanceCounter(&qpc);QueryPerformanceFrequency(&frequency);GetSystemTime(&utc);
            LOG_INFO(Render_Vulkan,"PARALLEL-VIEW-MODE-APPLIED mode={} generation={} signal={} qpc={} frequency={} utc={:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
                sidecar->view_applied_mode.Enabled(),changed?changed->generation:0,boundary_signal,qpc.QuadPart,frequency.QuadPart,
                utc.wYear,utc.wMonth,utc.wDay,utc.wHour,utc.wMinute,utc.wSecond,utc.wMilliseconds);
#else
            LOG_INFO(Render_Vulkan,"PARALLEL-VIEW-MODE-APPLIED mode={} generation={} signal={}",sidecar->view_applied_mode.Enabled(),changed?changed->generation:0,boundary_signal);
#endif
        }
    }
    // A mode change takes effect only after this stream and all ordered nodes
    // have been appended and owner pins have their submission signal.
    if(auto* sidecar=FindParallelRuntime(this);sidecar && sidecar->mode_controller && !sidecar->closing) {
        const u64 signal=boundary_signal;
        const auto request=sidecar->mode_controller->Requested();
        if(sidecar->ahead_context && !request.enabled) {
            std::scoped_lock ahead_lock{ahead_context_mutex};
            SetAheadMode(*sidecar->ahead_context,false);
        }
        if(sidecar->prepared_proof_context && !request.enabled)sidecar->prepared_proof_context->SetMode(false);
        const auto changed=sidecar->applied_mode.Apply(request,true);
        if(sidecar->ahead_context && sidecar->applied_mode.Enabled()) {
            std::scoped_lock ahead_lock{ahead_context_mutex};
            if(!sidecar->ahead_context->closing.load(std::memory_order_acquire))
                SetAheadMode(*sidecar->ahead_context,true);
        }
        if(sidecar->prepared_proof_context && sidecar->applied_mode.Enabled())sidecar->prepared_proof_context->SetMode(true);
        if((changed || !sidecar->mode_initial_logged) && sidecar->prepared_proof_context) {
            const auto state=sidecar->prepared_proof_context->state.load(std::memory_order_seq_cst);
            const auto active=sidecar->prepared_proof_context->active.load(std::memory_order_seq_cst);
#ifdef _WIN32
            LARGE_INTEGER qpc{},frequency{};SYSTEMTIME utc{};QueryPerformanceCounter(&qpc);QueryPerformanceFrequency(&frequency);GetSystemTime(&utc);
            LOG_INFO(Render_Vulkan,"PARALLEL-PREPARED-VIEW-STATE mode={} generation={} active={} control_generation={} signal={} qpc={} frequency={} utc={:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
                bool(state&1),state>>1,active,changed?changed->generation:0,signal,qpc.QuadPart,frequency.QuadPart,
                utc.wYear,utc.wMonth,utc.wDay,utc.wHour,utc.wMinute,utc.wSecond,utc.wMilliseconds);
#else
            LOG_INFO(Render_Vulkan,"PARALLEL-PREPARED-VIEW-STATE mode={} generation={} active={} control_generation={} signal={}",bool(state&1),state>>1,active,changed?changed->generation:0,signal);
#endif
        }
        if((changed || !sidecar->mode_initial_logged) && sidecar->ahead_context) {
            const auto& a=*sidecar->ahead_context;
            LOG_INFO(Render_Vulkan,"PARALLEL-PRODUCER-MODE mode={} preparing={} pool_quiescent={}",
                a.mode.load(std::memory_order_acquire),a.active.load(std::memory_order_acquire),a.pools.Quiescent());
        }
        if(changed || !sidecar->mode_initial_logged) {
            sidecar->mode_initial_logged=true;
#ifdef _WIN32
            LARGE_INTEGER qpc{},frequency{};SYSTEMTIME utc{};
            QueryPerformanceCounter(&qpc);QueryPerformanceFrequency(&frequency);GetSystemTime(&utc);
            LOG_INFO(Render_Vulkan,"PARALLEL-MODE-APPLIED mode={} generation={} signal={} qpc={} frequency={} utc={:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
                sidecar->applied_mode.Enabled(),changed?changed->generation:0,signal,qpc.QuadPart,frequency.QuadPart,
                utc.wYear,utc.wMonth,utc.wDay,utc.wHour,utc.wMinute,utc.wSecond,utc.wMilliseconds);
#else
            LOG_INFO(Render_Vulkan,"PARALLEL-MODE-APPLIED mode={} generation={} signal={}",sidecar->applied_mode.Enabled(),changed?changed->generation:0,signal);
#endif
        }
    }
#endif
    NATIVE_DIAGNOSTIC(++stats.splices);
}

void NativeRenderer::CopyDisplayCrop(const Native::ImageEntry& source, Native::ImageEntry& crop,
                                     vk::Extent2D visible) {
    registry->QueueUploadForUse(*const_cast<Native::ImageEntry*>(&source));
    Stream& s = Begin();
    PrepareImages();
    GlobalBarrier();
    const vk::ImageCopy region{
        .srcSubresource{.aspectMask = vk::ImageAspectFlagBits::eColor, .layerCount = 1},
        .dstSubresource{.aspectMask = vk::ImageAspectFlagBits::eColor, .layerCount = 1},
        .extent{visible.width, visible.height, 1},
    };
    CmdBuf{s.cmd}.copyImage(vk::Image{Handle<VkImage_T>(source.image->NativeHandle())},
                            vk::ImageLayout::eGeneral,
                            vk::Image{Handle<VkImage_T>(crop.image->NativeHandle())},
                            vk::ImageLayout::eGeneral, region);
    crop.rewrite = Native::ImageEntry::Rewrite::None;
    Native::NoteState(crop, Native::StateRewrite); // FEAT-SGT-079 (views2)
    Written(&crop);
    s.read.push_back(&source);
    s.written.push_back(&crop);
    s.buffers_written = true;
    ++s.commands;
}

const Native::ImageEntry* NativeRenderer::CropDisplay(const Native::ImageEntry& entry,
                                                      vk::Extent2D visible) {
    const auto& info = entry.info;
    if (info.size.width == visible.width && info.size.height == visible.height) {
        return &entry;
    }
    if (visible.width == 0 || visible.height == 0 || info.size.width < visible.width ||
        info.size.height < visible.height || info.num_samples != 1 || info.props.is_depth ||
        info.props.is_block || info.type != AmdGpu::ImageType::Color2D ||
        info.resources.levels != 1 || info.resources.layers != 1) {
        return nullptr;
    }
    auto crop_info = info;
    crop_info.size.width = visible.width;
    crop_info.size.height = visible.height;
    crop_info.UpdateSize();
    auto* crop = registry->Find(crop_info, false, frame);
    if (!crop || !crop->image || crop->info.size.width != visible.width ||
        crop->info.size.height != visible.height) {
        return nullptr;
    }
    CopyDisplayCrop(entry, *crop, visible);
    static std::atomic<u32> logged{};
    if (Sample(logged)) {
        LOG_INFO(Render_Vulkan,
                 "Native display: cropped {}x{} from {}x{} backing at {:#x}, pitch {}",
                 visible.width, visible.height, info.size.width, info.size.height,
                 info.guest_address, info.pitch);
    }
    return crop;
}

// FEAT-SGT-079 (ordered1, SHADGT_RECORDER_B_LOCKTIME=1): what the recorders' jobs did, by class
// (no ordered work, commuting writes only, hard ordered work) and kind, per recorder and summed,
// with the bits, the lookups that did ordered work, the layer checks, the binding repeats and the
// counting's own cost. `prime`: only take the starting values.
static void ReportOrderedWork(u32 slots, double per, double ticks_per_ns, double op_ns, bool prime) {
    namespace L = Native::LockTime;
    constexpr u32 R = L::kJobRows, K = L::kOrdClasses, B = L::OrdBits, P = L::Phases, Lk = L::Lookups;
    constexpr u32 oJobs = 0, oTicks = oJobs + R * K, oNet = oTicks + R * K, oPhase = oNet + R * K,
                  oBitJobs = oPhase + K * P, oBitTicks = oBitJobs + B, oBitEvents = oBitTicks + B,
                  oEmit = oBitEvents + B, oPipe = oEmit + B, oLookBit = oPipe + B, oScope = oLookBit + B,
                  oWrote = oScope + 64, oWroteTicks = oWrote + 3 * Lk, oWroteSampled = oWroteTicks + 3 * Lk,
                  oLook = oWroteSampled + 3 * Lk, oLookTicks = oLook + Lk, oLookSampled = oLookTicks + Lk,
                  oLayer = oLookSampled + Lk, oRepeat = oLayer + L::kLayerOutcomes, oRecorded = oRepeat + L::Repeats,
                  oNotes = oRecorded + 3,
                  oAllJobs = oNotes + 1, oInJob = oAllJobs + 1, N = oInJob + 1;
    using Row = std::array<u64, N>;
    static std::array<Row, L::kSlots> seen{};
    const auto flat = [](const L::Slot& s) {
        Row v{};
        u32 i = 0;
        const auto put = [&](const auto& arr) {
            for (const auto& c : arr) v[i++] = c.load(std::memory_order_relaxed);
        };
        const L::OrderedCounts& o = s.ord;
        put(o.jobs), put(o.ticks), put(o.net), put(o.phase), put(o.bit_jobs), put(o.bit_ticks);
        put(o.bit_events), put(o.emit_jobs), put(o.pipe_jobs), put(o.look_bit), put(o.scope_jobs);
        put(o.look_wrote), put(o.look_wrote_ticks), put(o.look_wrote_sampled);
        put(s.look), put(s.look_ticks), put(s.look_sampled), put(o.layer), put(o.repeat), put(o.recorded_only);
        v[i++] = o.notes.load(std::memory_order_relaxed);
        v[i++] = s.jobs.load(std::memory_order_relaxed);
        v[i++] = s.t[L::InJob].load(std::memory_order_relaxed);
        return v;
    };
    // FEAT-SGT-079 (views1): the binding repeats are global (counted on the binder thread too).
    static std::array<u64, L::Repeats> repeat_seen{};
    std::array<u64, L::Repeats> repeat_now{};
    for (u32 r = 0; r < L::Repeats; ++r) repeat_now[r] = L::g_repeat[r].load(std::memory_order_relaxed);
    // FEAT-SGT-079 (views2): where each job's first hard bit and first book bit were set (global).
    constexpr u32 FH = 2 * (L::Phases + 1) * 2, FB = 2 * L::OrdBits, FE = 2 * L::kSlots, FG = 2;
    static std::array<u64, FH + FB + FE + FG> first_seen{};
    std::array<u64, FH + FB + FE + FG> first_now{};
    for (u32 i = 0; i < FG; ++i) first_now[FH + FB + FE + i] = L::g_global_barrier[i].load(std::memory_order_relaxed); // stamps1
    for (u32 i = 0; i < FH; ++i) first_now[i] = L::g_first_hard[i].load(std::memory_order_relaxed);
    for (u32 i = 0; i < FB; ++i) first_now[FH + i] = L::g_first_bit[i].load(std::memory_order_relaxed);
    for (u32 i = 0; i < FE; ++i) first_now[FH + FB + i] = L::g_job_emit[i / 2][i % 2].load(std::memory_order_relaxed);
    if (prime) {
        for (u32 i = 0; i < slots; ++i) seen[i] = flat(L::g_slots[i]);
        repeat_seen = repeat_now;
        first_seen = first_now;
        return;
    }
    const auto ms = [&](double ticks) { return ticks / ticks_per_ns / 1e6 / per; };
    const auto fr = [&](u64 n) { return double(n) / per; };
    static constexpr std::array<const char*, R> rows{"draw", "dispatch direct", "dispatch indirect",
                                                     "fill/copy/write", "other", "mixed"};
    static constexpr std::array<const char*, B> bits{
        "region", "mirror", "buffer generation", "registry", "view", "pipeline", "sampler",
        "pending writes/mirrors", "write-back", "picture state", "copy/fill/clear", "barrier",
        "global barrier", "page take", "[c] stamps", "[c] sampler line", "[c] shared set", "[c] layer check",
        "[c] mirror queued"};
    static constexpr std::array<const char*, P> phases{"map", "picture", "pipeline", "binding", "emit",
                                                       "writeback", "stages", "vertices", "pass", "prepared"};
    static constexpr std::array<const char*, Lk> looks{
        "buffer memo hit", "buffer not memo-eligible", "buffer memo no entry", "buffer memo stale",
        "GuestBuffer memo fresh", "GuestBuffer memo stale", "GuestBuffer no memo", "texture empty",
        "texture not memo-eligible", "texture memo miss", "texture hit quiet", "texture hit with work",
        "BindBuffers calls", "BindTextures calls", "buffer route memo hit", "GuestBuffer from shader buffers"};
    Row sum{};
    bool any = false;
    const auto line = [&](const Row& d, const std::string& who) {
        u64 jobs = 0, ticks = 0, net = 0;
        std::array<u64, K> cj{}, ct{}, cn{};
        std::string by_kind;
        for (u32 r = 0; r < R; ++r) {
            u64 rj = 0;
            for (u32 c = 0; c < K; ++c) {
                const u32 at = r * K + c;
                cj[c] += d[oJobs + at], ct[c] += d[oTicks + at], cn[c] += d[oNet + at];
                rj += d[oJobs + at];
            }
            if (rj == 0) continue;
            by_kind += fmt::format("; {} {:.1f} = {:.1f}/{:.1f}/{:.1f} ({:.3f}/{:.3f}/{:.3f} ms)", rows[r], fr(rj),
                                   fr(d[oJobs + r * K]), fr(d[oJobs + r * K + 1]), fr(d[oJobs + r * K + 2]),
                                   ms(double(d[oTicks + r * K])), ms(double(d[oTicks + r * K + 1])),
                                   ms(double(d[oTicks + r * K + 2])));
        }
        for (u32 c = 0; c < K; ++c) jobs += cj[c], ticks += ct[c], net += cn[c];
        LOG_WARNING(Render_Vulkan,
                    "FEAT-SGT-079 ordered1 jobs, {} (a frame): {:.1f} jobs = no ordered work {:.1f} ({:.3f} ms, "
                    "net of lock/stop waits {:.3f}) + commuting writes only {:.1f} ({:.3f}, net {:.3f}) + hard "
                    "ordered work {:.1f} ({:.3f}, net {:.3f}; of them recorded GPU work only, copies and "
                    "barriers, {:.1f} ({:.3f}, net {:.3f})) | by kind, none/commuting/hard{} | sums: jobs "
                    "{:.1f} against LOCKTIME's {:.1f}, in-job ms {:.3f} against {:.3f}",
                    who, fr(jobs), fr(cj[0]), ms(double(ct[0])), ms(double(cn[0])), fr(cj[1]), ms(double(ct[1])),
                    ms(double(cn[1])), fr(cj[2]), ms(double(ct[2])), ms(double(cn[2])), fr(d[oRecorded]),
                    ms(double(d[oRecorded + 1])), ms(double(d[oRecorded + 2])), by_kind, fr(jobs),
                    fr(d[oAllJobs]), ms(double(ticks)), ms(double(d[oInJob])));
    };
    for (u32 i = 0; i < slots; ++i) {
        const auto cur = flat(L::g_slots[i]);
        Row d{};
        for (u32 k = 0; k < N; ++k) d[k] = cur[k] - seen[i][k];
        seen[i] = cur;
        if (L::g_slots[i].kind.load(std::memory_order_relaxed) != L::KindRecorder || d[oAllJobs] == 0) continue;
        const u8 owner = L::g_slots[i].owner.load(std::memory_order_relaxed);
        line(d, fmt::format("recorder owner {} slot {}", owner, i));
        for (u32 k = 0; k < N; ++k) sum[k] += d[k];
        any = true;
    }
    if (!any) return;
    line(sum, "all recorders");
    const auto& d = sum;
    std::string by_bit, emit, pipe, look_bits;
    for (u32 b = 0; b < B; ++b) {
        if (d[oBitJobs + b] != 0 || d[oBitEvents + b] != 0) {
            by_bit += fmt::format("{}{} {:.1f} jobs ({:.3f} ms), {:.1f} events", by_bit.empty() ? "" : "; ", bits[b],
                                  fr(d[oBitJobs + b]), ms(double(d[oBitTicks + b])), fr(d[oBitEvents + b]));
        }
        if (d[oEmit + b] != 0) emit += fmt::format("{}{} {:.1f}", emit.empty() ? "" : ", ", bits[b], fr(d[oEmit + b]));
        if (d[oPipe + b] != 0) pipe += fmt::format("{}{} {:.1f}", pipe.empty() ? "" : ", ", bits[b], fr(d[oPipe + b]));
        if (d[oLookBit + b] != 0) {
            look_bits += fmt::format("{}{} {:.1f}", look_bits.empty() ? "" : ", ", bits[b], fr(d[oLookBit + b]));
        }
    }
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 ordered1 kinds, all recorders (a frame; [c] commutes; ms of the jobs with it): {} | "
                "set in the emit phase, jobs: {} | set in the pipeline phase, jobs: {}",
                by_bit, emit.empty() ? "none" : emit, pipe.empty() ? "none" : pipe);
    std::string ph;
    static constexpr std::array<const char*, K> classes{"none", "commuting", "hard"};
    for (u32 c = 0; c < K; ++c) {
        ph += fmt::format("{}{}:", c ? " | " : "", classes[c]);
        for (u32 p = 0; p < P; ++p) ph += fmt::format(" {} {:.3f}", phases[p], ms(double(d[oPhase + c * P + p])));
    }
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 ordered1 lock-hold phases by job class, all recorders (ms a frame; inside `mutex` "
                "only, a proxy for the ordered part of a job, not an exact split): {}",
                ph);
    std::string lk;
    for (u32 k = 0; k < L::kTimedLookups && k < looks.size(); ++k) {
        const u64 n = d[oLook + k];
        if (n == 0) continue;
        // By class: commuting writes only, recorded GPU work only, a book or picture change.
        u64 w_all = 0, wt_all = 0, ws_all = 0;
        std::string parts;
        static constexpr std::array<const char*, 3> wrote{"commuting only", "copies/barriers only",
                                                          "book or picture change"};
        for (u32 c = 0; c < 3; ++c) {
            const u64 w = d[oWrote + c * Lk + k], wt = d[oWroteTicks + c * Lk + k], ws = d[oWroteSampled + c * Lk + k];
            w_all += w, wt_all += wt, ws_all += ws;
            parts += fmt::format(", {} {:.1f} ({:.3f} ms)", wrote[c], fr(w),
                                 ws ? ms(double(wt) * double(w) / double(ws)) : 0.0);
        }
        const u64 ls = d[oLookSampled + k];
        const u64 quiet = n > w_all ? n - w_all : 0;
        const u64 quiet_ticks = d[oLookTicks + k] > wt_all ? d[oLookTicks + k] - wt_all : 0;
        const u64 quiet_sampled = ls > ws_all ? ls - ws_all : 0;
        lk += fmt::format("{}{} {:.1f}: changed nothing {:.1f} ({:.3f} ms){}", lk.empty() ? "" : "; ", looks[k],
                          fr(n), fr(quiet),
                          quiet_sampled ? ms(double(quiet_ticks) * double(quiet) / double(quiet_sampled)) : 0.0,
                          parts);
    }
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 ordered1 lookups, all recorders (a frame; ms inclusive, from the one in 16 timed): "
                "{} | outermost lookups that did ordered work, by kind: {}",
                lk, look_bits.empty() ? "none" : look_bits);
    std::string sites;
    for (u32 s = 0; s < Native::OrderedTiming::SiteCount; ++s) {
        if (d[oScope + s] == 0) continue;
        sites += fmt::format("{}{} {:.1f}", sites.empty() ? "" : ", ", Native::OrderedTiming::kName[s],
                             fr(d[oScope + s]));
    }
    Row rp = d;
    for (u32 r = 0; r < L::Repeats; ++r) rp[oRepeat + r] = repeat_now[r] - repeat_seen[r];
    repeat_seen = repeat_now;
    const auto pct = [](u64 a, u64 b) { return b ? 100.0 * double(a) / double(b) : 0.0; };
    const double repeat_ms = rp[oRepeat + L::RepTimed]
                                 ? ms(double(rp[oRepeat + L::RepTicks]) * double(rp[oRepeat + L::RepPushAll]) /
                                      double(rp[oRepeat + L::RepTimed]))
                                 : 0.0;
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 ordered1 checks, all recorders (a frame): layer checks read only {:.1f}, checked "
                "(frame mark or post) {:.1f}, marked stale {:.1f} | binding repeats against the previous push on "
                "the same recorder: buffer slots {:.1f} of {:.1f} ({:.1f}%), image slots {:.1f} of {:.1f} "
                "({:.1f}%), sets {:.1f} of {:.1f} ({:.1f}%), sets with no key {:.1f}, pushes with every set the "
                "same {:.1f} of {:.1f} ({:.1f}%) | jobs that entered each DIAG-SGT-023 site: {} | counting: "
                "{:.1f} notes {:.4f} ms + repeat compares {:.4f} ms a frame",
                fr(d[oLayer]), fr(d[oLayer + 1]), fr(d[oLayer + 2]), fr(rp[oRepeat + L::RepBufSame]),
                fr(rp[oRepeat + L::RepBufAll]), pct(rp[oRepeat + L::RepBufSame], rp[oRepeat + L::RepBufAll]),
                fr(rp[oRepeat + L::RepImgSame]), fr(rp[oRepeat + L::RepImgAll]),
                pct(rp[oRepeat + L::RepImgSame], rp[oRepeat + L::RepImgAll]), fr(rp[oRepeat + L::RepSetSame]),
                fr(rp[oRepeat + L::RepSetAll]), pct(rp[oRepeat + L::RepSetSame], rp[oRepeat + L::RepSetAll]),
                fr(rp[oRepeat + L::RepSetNoKey]), fr(rp[oRepeat + L::RepPushSame]), fr(rp[oRepeat + L::RepPushAll]),
                pct(rp[oRepeat + L::RepPushSame], rp[oRepeat + L::RepPushAll]), sites.empty() ? "none" : sites,
                fr(d[oNotes]), double(d[oNotes]) * op_ns / 1e6 / per, repeat_ms);
    // FEAT-SGT-079 (views2): for the free-jobs build: in which phase a job's first hard bit (and
    // first book bit: a hard bit that is no copy or barrier) was set, and whether the job had
    // recorded a command into its own ring by then (a fall-back there needs a rewind).
    std::array<u64, FH + FB + FE + FG> fd{};
    for (u32 i = 0; i < FH + FB + FE + FG; ++i) fd[i] = first_now[i] - first_seen[i];
    std::string emit_by_slot; // jobs that recorded a command into their own ring, by recorder slot
    for (u32 i = 0; i < L::kSlots; ++i) {
        const u64 no = fd[FH + FB + 2 * i], yes = fd[FH + FB + 2 * i + 1];
        if (no + yes == 0) continue;
        emit_by_slot += fmt::format("{}slot {} (owner {}) {:.1f} of {:.1f}", emit_by_slot.empty() ? "" : ", ", i,
                                    u32(L::g_slots[i].owner.load(std::memory_order_relaxed)), fr(yes), fr(no + yes));
    }
    first_seen = first_now;
    static constexpr std::array<const char*, L::Phases + 1> fphases{
        "map", "picture", "pipeline", "binding", "emit", "writeback", "bind stages", "bind vertices",
        "bind pass", "bind prepared", "none"};
    std::array<std::string, 2> first_text;
    std::array<std::array<u64, 2>, 2> first_sum{};
    for (u32 book = 0; book < 2; ++book) {
        for (u32 ph = 0; ph <= L::Phases; ++ph) {
            const u64 no = fd[(book * (L::Phases + 1) + ph) * 2], yes = fd[(book * (L::Phases + 1) + ph) * 2 + 1];
            first_sum[book][0] += no, first_sum[book][1] += yes;
            if (no + yes == 0) continue;
            first_text[book] += fmt::format("{}{} {:.1f} (emitted before: no {:.1f}, yes {:.1f})",
                                            first_text[book].empty() ? "" : ", ", fphases[ph], fr(no + yes),
                                            fr(no), fr(yes));
        }
        std::string by_bit;
        for (u32 k = 0; k < L::OrdBits; ++k) {
            if (const u64 n = fd[FH + book * L::OrdBits + k]; n != 0) {
                by_bit += fmt::format("{}{} {:.1f}", by_bit.empty() ? "" : ", ", bits[k], fr(n));
            }
        }
        first_text[book] += fmt::format(" | by its kind: {}", by_bit.empty() ? "none" : by_bit);
    }
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 views2 first hard work, all recorders (jobs a frame): first hard bit {:.1f} "
                "(no command recorded before it {:.1f}, some {:.1f}): {} || first book bit (hard, not a copy "
                "or barrier) {:.1f} (no command before {:.1f}, some {:.1f}): {} || jobs that recorded any command into "
                "their own ring, by recorder (0 of N: no watch there, its 'no' void): {} || global barriers in a "
                "job: entered {:.1f}, recorded {:.1f}, skipped as a repeat {:.1f}",
                fr(first_sum[0][0] + first_sum[0][1]), fr(first_sum[0][0]), fr(first_sum[0][1]),
                first_text[0].empty() ? "none" : first_text[0], fr(first_sum[1][0] + first_sum[1][1]),
                fr(first_sum[1][0]), fr(first_sum[1][1]), first_text[1].empty() ? "none" : first_text[1],
                emit_by_slot.empty() ? "none" : emit_by_slot, fr(fd[FH + FB + FE] + fd[FH + FB + FE + 1]),
                fr(fd[FH + FB + FE + 1]), fr(fd[FH + FB + FE]));
}

// FEAT-SGT-079 (free1, SHADGT_RECORDER_B_FREE=1 with SHADGT_RECORDER_B_LOCKTIME=1; stage 1, counting
// only): the draw jobs that are free candidates, what they turned out to do, and the state only
// `mutex` protects that the ones with no hard bit touched (the read inventory's sites and marks).
// Global counts, the change since the last line, a frame; ms are ordered1's net time.
static void ReportFreeJobs(u32 slots, double per, double ticks_per_ns, bool prime) {
    namespace L = Native::LockTime;
    namespace T = Native::OrderedTiming;
    L::g_free_site_mask.store(T::kMutexOnlySites, std::memory_order_relaxed);
    if (!L::FreeOn()) return;
    if (prime && L::FreeAsked() != '1') {
        LOG_WARNING(Render_Vulkan, "FEAT-SGT-079 free1: SHADGT_RECORDER_B_FREE={} is not built; it counts as "
                                   "stage 1 (no job skips the turn or the mutex)",
                    L::FreeAsked());
    }
    L::FreeCounts& f = L::g_free;
    constexpr u32 B = L::OrdBits, P = L::Phases + 1, S = 64, Rd = L::FreeReads, K = 16;
    enum : u32 {
        oCand, oCandN, oClean, oCleanN, oEasy, oEasyN, oAll, oAllN, oCandDraw, oDrawNot, oTouch, oTouchN,
        oRo, oRoN, oRoGb, oRoGbN, oCls, oClsN = oCls + 3, oBit = oClsN + 3, oPh = oBit + B, oSite = oPh + P,
        oRead = oSite + S, oSoleSite = oRead + Rd, oSoleSiteN = oSoleSite + S, oSoleRead = oSoleSiteN + S,
        oSoleReadN = oSoleRead + Rd, oSlotAll = oSoleReadN + Rd, oSlotClean = oSlotAll + K, oSlotEasy = oSlotClean + K,
        oExcl = oSlotEasy + K, oExclN = oExcl + 5, N = oExclN + 5
    };
    std::array<u64, N> now{};
    const auto ld = [](const std::atomic<u64>& c) { return c.load(std::memory_order_relaxed); };
    now[oCand] = ld(f.cand_jobs), now[oCandN] = ld(f.cand_net), now[oClean] = ld(f.clean_jobs);
    now[oCleanN] = ld(f.clean_net), now[oEasy] = ld(f.easy_jobs), now[oEasyN] = ld(f.easy_net);
    now[oAll] = ld(f.all_jobs), now[oAllN] = ld(f.all_net), now[oCandDraw] = ld(f.cand_draw_only);
    now[oDrawNot] = ld(f.draw_only_not_cand), now[oTouch] = ld(f.touched_jobs), now[oTouchN] = ld(f.touched_net);
    now[oRo] = ld(f.ro_jobs), now[oRoN] = ld(f.ro_net), now[oRoGb] = ld(f.ro_gb_jobs), now[oRoGbN] = ld(f.ro_gb_net);
    for (u32 i = 0; i < 3; ++i) now[oCls + i] = ld(f.cls_jobs[i]), now[oClsN + i] = ld(f.cls_net[i]);
    for (u32 i = 0; i < B; ++i) now[oBit + i] = ld(f.hard_bit[i]);
    for (u32 i = 0; i < P; ++i) now[oPh + i] = ld(f.hard_phase[i]);
    for (u32 i = 0; i < S; ++i) now[oSite + i] = ld(f.site_jobs[i]);
    for (u32 i = 0; i < Rd; ++i) now[oRead + i] = ld(f.read_jobs[i]);
    for (u32 i = 0; i < S; ++i) now[oSoleSite + i] = ld(f.sole_site[i]), now[oSoleSiteN + i] = ld(f.sole_site_net[i]);
    for (u32 i = 0; i < Rd; ++i) now[oSoleRead + i] = ld(f.sole_read[i]), now[oSoleReadN + i] = ld(f.sole_read_net[i]);
    for (u32 i = 0; i < 5; ++i) now[oExcl + i] = ld(f.excl_jobs[i]), now[oExclN + i] = ld(f.excl_net[i]); // free2
    for (u32 i = 0; i < K; ++i) {
        now[oSlotAll + i] = ld(f.slot_all[i]), now[oSlotClean + i] = ld(f.slot_clean[i]);
        now[oSlotEasy + i] = ld(f.slot_easy[i]);
    }
    static std::array<u64, N> seen{};
    std::array<u64, N> d{};
    for (u32 i = 0; i < N; ++i) d[i] = now[i] - seen[i];
    seen = now;
    if (prime) return;
    const auto fr = [&](u64 n) { return double(n) / per; };
    const auto ms = [&](u64 ticks) { return double(ticks) / ticks_per_ns / 1e6 / per; };
    const auto pct = [](u64 a, u64 b) { return b ? 100.0 * double(a) / double(b) : 0.0; };
    static constexpr std::array<const char*, B> bits{
        "region", "mirror", "buffer generation", "registry", "view", "pipeline", "sampler",
        "pending writes/mirrors", "write-back", "picture state", "copy/fill/clear", "barrier",
        "global barrier", "page take", "[c] stamps", "[c] sampler line", "[c] shared set", "[c] layer check",
        "[c] mirror queued"};
    static constexpr std::array<const char*, P> phases{"map", "picture", "pipeline", "binding", "emit", "writeback",
                                                       "bind stages", "bind vertices", "bind pass", "bind prepared",
                                                       "none"};
    static constexpr std::array<const char*, Rd> reads{
        "texture extent clamp*", "bind hash*", "HUD batch flag*", "per-frame drop flag*", "ahead arena counters*",
        "texture hit quiet test", "buffer hit stamped in place", "rewrite flags", "rewrite work",
        "new list", "targets off the memo", "write-backs with GPU writes", "prepare images with work",
        "long sets upkeep", "per-frame drop due", "mirror with dirty pages", "HUD batch closed", "picture written (write clock)",
        "fill history forgotten", "CPU write-back Admit/OverLimit", "write-back queued", "pipeline full lookup",
        "long set unlocked", "S8 way back applied", "layer change applied", "mirror live index", "mirror candidate path (unused)",
        "view checks (check-only, not touched)", "region refresh work", "mirror intents emitted",
        "snapshot path not read", "import work", "HUD batch opened", "region live index",
        "write-back already queued (list read)"};
    // free2: the freed class clean once batches 1 to k are converted (1: one-value globals, 2: picture
    // state, 3: none left (its marks are work), 4: lookup sites); work found (rewrite, new list, ...) and
    // the sites left in the mask stay.
    std::string batches;
    for (u32 k = 1; k < 5; ++k) {
        batches += fmt::format("{}up to {} {:.1f} ({:.2f} ms, {:.1f}%)", k == 1 ? "" : ", ", k, fr(d[oExcl + k]),
                               ms(d[oExclN + k]), pct(d[oExclN + k], d[oAllN]));
    }
    std::string by_bit, by_phase, by_site, by_read, by_slot, sole;
    for (u32 i = 0; i < B; ++i)
        if (d[oBit + i]) by_bit += fmt::format("{}{} {:.1f}", by_bit.empty() ? "" : ", ", bits[i], fr(d[oBit + i]));
    for (u32 i = 0; i < P; ++i)
        if (d[oPh + i]) by_phase += fmt::format("{}{} {:.1f}", by_phase.empty() ? "" : ", ", phases[i], fr(d[oPh + i]));
    for (u32 i = 0; i < S && i < T::SiteCount; ++i)
        if (d[oSite + i]) by_site += fmt::format("{}{} {:.1f}", by_site.empty() ? "" : ", ", T::kName[i], fr(d[oSite + i]));
    for (u32 i = 0; i < Rd; ++i)
        if (d[oRead + i]) by_read += fmt::format("{}{} {:.1f}", by_read.empty() ? "" : ", ", reads[i], fr(d[oRead + i]));
    for (u32 i = 0; i < S && i < T::SiteCount; ++i)
        if (d[oSoleSite + i]) sole += fmt::format("{}{} {:.1f} ({:.2f} ms)", sole.empty() ? "" : ", ", T::kName[i],
                                         fr(d[oSoleSite + i]), ms(d[oSoleSiteN + i]));
    for (u32 i = 0; i < Rd; ++i)
        if (d[oSoleRead + i]) sole += fmt::format("{}{} {:.1f} ({:.2f} ms)", sole.empty() ? "" : ", ", reads[i],
                                         fr(d[oSoleRead + i]), ms(d[oSoleReadN + i]));
    // The overlap bound: a slot's clean time can at most run beside the other slots' job time;
    // the sum can at most be the job time of all slots but the busiest.
    double bound_clean = 0, bound_easy = 0;
    u64 all_jobs_net = 0, busiest = 0;
    for (u32 i = 0; i < slots && i < K; ++i) all_jobs_net += d[oSlotAll + i], busiest = std::max(busiest, d[oSlotAll + i]);
    for (u32 i = 0; i < slots && i < K; ++i) {
        if (d[oSlotAll + i] == 0) continue;
        const u64 others = all_jobs_net - d[oSlotAll + i];
        bound_clean += ms(std::min(d[oSlotClean + i], others));
        bound_easy += ms(std::min(d[oSlotEasy + i], others));
        by_slot += fmt::format("{}slot {} jobs {:.2f} ms, clean {:.2f}, clean but for * {:.2f}",
                               by_slot.empty() ? "" : "; ", i, ms(d[oSlotAll + i]), ms(d[oSlotClean + i]),
                               ms(d[oSlotEasy + i]));
    }
    bound_clean = std::min(bound_clean, ms(all_jobs_net - busiest));
    bound_easy = std::min(bound_easy, ms(all_jobs_net - busiest));
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 free1 stage 1 (a frame; counting only, the turn and mutex as before; ms net; free2 "
                "conversions {}): jobs "
                "{:.1f} ({:.2f} ms); free candidates (draws) {:.1f} ({:.2f} ms; of them draw-only by ordered1 {:.1f}; "
                "draw-only jobs not candidates {:.1f}): no ordered bit {:.1f} ({:.2f} ms), commuting only {:.1f} "
                "({:.2f} ms), turned hard {:.1f} ({:.2f} ms) | turned hard by first hard bit: {} | by its phase: {} "
                "|| freed class (no hard bit): touched mutex-only state {:.1f} ({:.2f} ms; must be 0 for a class "
                "to free; each entry below costs its jobs), clean {:.1f} ({:.2f} ms, {:.1f}% of job time), clean "
                "but for the one-value marks (*) {:.1f} ({:.2f} ms, {:.1f}%) | by site entered: {} | by mark: {} | the only touch but * (what fixing it alone frees): {} "
                "| clean if batches were converted (the marks of each batch left out): {} "
                "|| by slot: {} | overlap bound (each slot's clean time against the others' job time, not a "
                "forecast): clean {:.2f} ms, clean but for * {:.2f} ms || all jobs, copies/barriers only {:.1f} "
                "({:.2f} ms), of them with a global barrier (through FlushWritebacks: not free as recorded) "
                "{:.1f} ({:.2f} ms), without {:.1f} ({:.2f} ms)",
                L::FreeConvert() ? "on (SHADGT_RECORDER_B_CONVERT=1)" : "types only", fr(d[oAll]), ms(d[oAllN]), fr(d[oCand]), ms(d[oCandN]), fr(d[oCandDraw]), fr(d[oDrawNot]),
                fr(d[oCls]), ms(d[oClsN]), fr(d[oCls + 1]), ms(d[oClsN + 1]), fr(d[oCls + 2]), ms(d[oClsN + 2]),
                by_bit.empty() ? "none" : by_bit, by_phase.empty() ? "none" : by_phase, fr(d[oTouch]),
                ms(d[oTouchN]), fr(d[oClean]), ms(d[oCleanN]), pct(d[oCleanN], d[oAllN]), fr(d[oEasy]),
                ms(d[oEasyN]), pct(d[oEasyN], d[oAllN]), by_site.empty() ? "none" : by_site,
                by_read.empty() ? "none" : by_read, sole.empty() ? "none" : sole, batches, by_slot.empty() ? "none" : by_slot, bound_clean, bound_easy,
                fr(d[oRo]), ms(d[oRoN]), fr(d[oRoGb]), ms(d[oRoGbN]), fr(d[oRo] - d[oRoGb]),
                ms(d[oRoN] - d[oRoGbN]));
}
// FEAT-SGT-079 (SHADGT_RECORDER_B_LOCKTIME=1): the 10 s lines of lock_time.h, one per thread with a
// slot (recorders, the sequencer) and a summary, written by the thread that counts the frame
// (under `mutex`, once in 10 s). Per-frame means in ms; nothing is reset, each line is the change
// since the last one.
static void ReportLockTime() {
    namespace L = Native::LockTime;
    using Clock = std::chrono::steady_clock;
    constexpr u32 N = 56;    // the flat values of a slot, in Flat's order
    constexpr u32 kCpu = 53; // the CPU time's place in it
    static bool started = false;
    static Clock::time_point since;
    static u64 since_ticks = 0, since_frames = 0, since_jobs_overlap = 0, since_wait_overlap = 0;
    static std::array<std::array<u64, N>, L::kSlots> seen{};
    static std::array<std::array<u64, 3 * L::Lookups>, L::kSlots> seen_look{}; // count, ticks, sampled
    static std::array<u64, 3 * L::Kinds + L::Kinds * L::Kinds> seen_shared{};
    static double read_ns = 0, op_ns = 0;
    const auto now = Clock::now();
    const u64 now_ticks = L::Ticks();
#ifdef _WIN32
    const auto cpu_100ns = [](u64 handle) -> u64 {
        FILETIME created{}, exited{}, kernel{}, user{};
        if (!handle || !GetThreadTimes(reinterpret_cast<HANDLE>(handle), &created, &exited, &kernel, &user)) {
            return 0;
        }
        return (u64(kernel.dwHighDateTime) << 32 | kernel.dwLowDateTime) +
               (u64(user.dwHighDateTime) << 32 | user.dwLowDateTime);
    };
#else
    const auto cpu_100ns = [](u64) -> u64 { return 0; };
#endif
    const auto flat = [&](const L::Slot& s) {
        std::array<u64, N> v{};
        u32 i = 0;
        const auto put = [&](const std::atomic<u64>& c) { v[i++] = c.load(std::memory_order_relaxed); };
        for (const auto& c : s.t) put(c);
        for (const auto& row : s.wait) for (const auto& c : row) put(c);
        for (const auto& row : s.hold) for (const auto& c : row) put(c);
        for (const auto& c : s.waited_behind) put(c);
        for (const auto& c : s.phase) put(c);
        put(s.stop_in_hold);
        put(s.stop_in_job);
        put(s.yield_in_job);
        put(s.holds);
        put(s.waits);
        put(s.jobs);
        put(s.clock_reads);
        put(s.shared_ops);
        v[i++] = cpu_100ns(s.handle.load(std::memory_order_relaxed));
        put(s.runs);
        put(s.seq_follow);
        return v;
    };
    const auto flat_shared = [&] {
        std::array<u64, 3 * L::Kinds + L::Kinds * L::Kinds> v{};
        u32 i = 0;
        for (const auto& c : L::g_shared.wait) v[i++] = c.load(std::memory_order_relaxed);
        for (const auto& c : L::g_shared.hold) v[i++] = c.load(std::memory_order_relaxed);
        for (const auto& c : L::g_shared.holds) v[i++] = c.load(std::memory_order_relaxed);
        for (const auto& row : L::g_shared.waited_behind) for (const auto& c : row) v[i++] = c.load(std::memory_order_relaxed);
        return v;
    };
    const u32 slots = std::min<u32>(L::g_slot_count.load(std::memory_order_relaxed), u32(L::kSlots));
    if (!started) {
        started = true;
#ifdef _WIN32
        L::g_thread_handle.store(+[]() -> u64 {
            return reinterpret_cast<u64>(OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, GetCurrentThreadId()));
        });
#endif
        // The counting's own cost: a clock read and an uncontended atomic add, each timed 4096 times.
        const auto t0 = Clock::now();
        u64 sink = 0;
        for (u32 k = 0; k < 4096; ++k) sink += L::Ticks();
        const auto t1 = Clock::now();
        std::atomic<u64> probe{sink};
        for (u32 k = 0; k < 4096; ++k) probe.fetch_add(1, std::memory_order_acq_rel);
        const auto t2 = Clock::now();
        read_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / 4096;
        op_ns = std::chrono::duration<double, std::nano>(t2 - t1).count() / 4096;
        since = now;
        since_ticks = now_ticks;
        since_frames = L::g_frames.load(std::memory_order_relaxed);
        for (u32 i = 0; i < slots; ++i) seen[i] = flat(L::g_slots[i]);
        seen_shared = flat_shared();
        since_jobs_overlap = L::g_jobs.total.load(std::memory_order_relaxed);
        since_wait_overlap = L::g_waiting.total.load(std::memory_order_relaxed);
        ReportOrderedWork(slots, 1.0, 1.0, op_ns, true); // FEAT-SGT-079 (ordered1)
        ReportFreeJobs(slots, 1.0, 1.0, true); // FEAT-SGT-079 (free1)
        LOG_WARNING(Render_Vulkan,
                    "FEAT-SGT-079 lock time on (SHADGT_RECORDER_B_LOCKTIME=1): a clock read costs {:.1f} ns, an "
                    "atomic add {:.1f} ns (uncontended); lines every 10 s",
                    read_ns, op_ns);
        return;
    }
    if (now - since < std::chrono::seconds{10}) {
        return;
    }
    const double wall_ns = std::chrono::duration<double, std::nano>(now - since).count();
    const double ticks_per_ns = double(now_ticks - since_ticks) / wall_ns;
    const u64 frames_now = L::g_frames.load(std::memory_order_relaxed);
    const u64 frames = frames_now - since_frames;
    const double per = frames ? double(frames) : 1.0;
    const auto ms = [&](u64 ticks) { return double(ticks) / ticks_per_ns / 1e6 / per; };
    static constexpr std::array<const char*, L::Kinds> kinds{"other", "recorder", "sequencer", "mapping"};
    double counting_ms_total = 0;
    for (u32 i = 0; i < slots; ++i) {
        const auto cur = flat(L::g_slots[i]);
        std::array<u64, N> d{};
        for (u32 k = 0; k < N; ++k) d[k] = cur[k] - seen[i][k];
        if (cur[kCpu] < seen[i][kCpu] || seen[i][kCpu] == 0) d[kCpu] = 0; // no CPU read before
        seen[i] = cur;
        const auto at = [&](u32 k) { return d[k]; };
        // Flat's order: t 0..6, wait[0] 7..12, wait[1] 13..18, hold[0] 19..24, hold[1] 25..30,
        // waited_behind 31..34, phase 35..44, stop_in_hold 45, stop_in_job 46, yield_in_job 47,
        // holds 48, waits 49, jobs 50, clock_reads 51, shared_ops 52, cpu 53, runs 54, seq_follow 55.
        u64 wait_out = 0, wait_in = 0, hold_out = 0, hold_in = 0, phases = 0;
        std::array<u64, L::Sites> hold_site{};
        for (u32 s = 0; s < L::Sites; ++s) {
            wait_out += at(7 + s);
            wait_in += at(13 + s);
            hold_out += at(19 + s);
            hold_in += at(25 + s);
            hold_site[s] = at(19 + s) + at(25 + s);
        }
        for (u32 ph = 0; ph < L::Phases; ++ph) phases += at(35 + ph);
        const u64 hold_all = hold_out + hold_in;
        const u64 stop_free = at(46) > at(45) ? at(46) - at(45) : 0;
        const u64 in_job = at(L::InJob);
        const u64 taken = wait_in + hold_in + at(47) + stop_free;
        const u64 free = in_job > taken ? in_job - taken : 0;
        const u8 kind = L::g_slots[i].kind.load(std::memory_order_relaxed);
        const u8 owner = L::g_slots[i].owner.load(std::memory_order_relaxed);
        const u64 window_ticks = now_ticks - since_ticks;
        // The sequencer's holds happen while it replays: inside busy already.
        const u64 outside = kind == L::KindSequencer ? 0 : wait_out + hold_out;
        const u64 behind_known = at(31) + at(32) + at(33) + at(34);
        const u64 wait_all = wait_out + wait_in;
        const u64 loop = at(L::Turn) + at(L::QueueWait) + in_job + outside + at(L::SeqIdle) +
                         at(L::SeqBusy) + (at(L::StopWait) > at(46) ? at(L::StopWait) - at(46) : 0) +
                         (at(L::Yield) > at(47) ? at(L::Yield) - at(47) : 0);
        const u64 residual = window_ticks > loop ? window_ticks - loop : 0;
        const double counting_ms = (double(at(51)) * read_ns + double(at(52)) * op_ns) / 1e6 / per;
        counting_ms_total += counting_ms;
        const double cpu_ms = double(at(53)) / 1e4 / per;
        const double wall_ms = wall_ns / 1e6 / per;
        LOG_WARNING(Render_Vulkan,
                    "FEAT-SGT-079 lock time, {} {} slot {} (ms a frame): turn {:.3f}; queue wait {:.3f}; in jobs "
                    "{:.3f} = lock wait {:.3f} + hold {:.3f} + stop waits not holding {:.3f} + yield {:.3f} + "
                    "free {:.3f}; outside jobs: lock wait {:.3f}, hold {:.3f}; stop waits {:.3f} (holding "
                    "{:.3f}); sequencer busy {:.3f} (following an owner's lists {:.3f}), idle {:.3f}; not timed {:.3f} | hold by site draw/dispatch/"
                    "fill/mapping/lists/other {:.3f}/{:.3f}/{:.3f}/{:.3f}/{:.3f}/{:.3f} | hold phases map/"
                    "picture/pipeline/binding/emit/writeback/other {:.3f}/{:.3f}/{:.3f}/{:.3f}/{:.3f}/{:.3f}/"
                    "{:.3f}, binding split stages/vertices/pass/prepared/rest {:.3f}/{:.3f}/{:.3f}/{:.3f}/{:.3f} | waited behind recorder/sequencer/mapping/other/unknown {:.3f}/{:.3f}/{:.3f}/{:.3f}/"
                    "{:.3f} | "
                    "a frame: jobs {:.1f}, holds {:.1f}, lock waits {:.1f}, runs ended {:.1f} | CPU {:.3f} of wall {:.3f} | "
                    "counting {:.4f}",
                    kinds[kind < L::Kinds ? kind : 0],
                    owner == 0xff ? std::string{} : fmt::format("owner {}", owner), i, ms(at(L::Turn)), ms(at(L::QueueWait)), ms(in_job),
                    ms(wait_in), ms(hold_in), ms(stop_free), ms(at(47)), ms(free), ms(wait_out), ms(hold_out),
                    ms(at(L::StopWait)), ms(at(45)), ms(at(L::SeqBusy)), ms(at(55)), ms(at(L::SeqIdle)), ms(residual),
                    ms(hold_site[0]), ms(hold_site[1]), ms(hold_site[2]), ms(hold_site[3]), ms(hold_site[4]),
                    ms(hold_site[5]), ms(at(35)), ms(at(36)), ms(at(37)),
                    ms(at(38) + at(41) + at(42) + at(43) + at(44)), ms(at(39)), ms(at(40)),
                    ms(hold_all > phases ? hold_all - phases : 0), ms(at(41)), ms(at(42)), ms(at(43)), ms(at(44)),
                    ms(at(38)),
                    ms(at(32)), ms(at(33)), ms(at(34)),
                    ms(at(31)), ms(wait_all > behind_known ? wait_all - behind_known : 0), double(at(50)) / per, double(at(48)) / per, double(at(49)) / per,
                    double(at(54)) / per, cpu_ms,
                    wall_ms, counting_ms);
        // FEAT-SGT-079: the stage lookups by how they were answered: a frame's count and its
        // estimated ms (the sampled one in 16's mean time times the count; inclusive).
        std::array<u64, 3 * L::Lookups> look_now{};
        for (u32 k = 0; k < L::Lookups; ++k) {
            look_now[k] = L::g_slots[i].look[k].load(std::memory_order_relaxed);
            look_now[L::Lookups + k] = L::g_slots[i].look_ticks[k].load(std::memory_order_relaxed);
            look_now[2 * L::Lookups + k] = L::g_slots[i].look_sampled[k].load(std::memory_order_relaxed);
        }
        std::string looks;
        static constexpr std::array<const char*, L::Lookups> look_names{
            "buffer memo hit", "buffer not memo-eligible", "buffer memo no entry", "buffer memo stale",
            "GuestBuffer memo fresh", "GuestBuffer memo stale", "GuestBuffer no memo", "texture empty",
            "texture not memo-eligible", "texture memo miss", "texture hit quiet", "texture hit with work",
            "BindBuffers calls", "BindTextures calls", "buffer route memo hit",
            "GuestBuffer from shader buffers", "buffer outcome page table",
            "buffer outcome imported view", "buffer outcome GuestBuffer",
            "| no entry bound by: GuestBuffer copying", "GuestBuffer mirror", "GuestBuffer other",
            "imported view", "page table", "nothing", "| no entry seen before: this frame",
            "last frame this thread", "last frame another", "two or more frames ago", "never",
            "| no entry in per-frame or listed memory", "| route memo: stale generations or cut",
            "stale copy or menus", "stored", "not stored", "stored over a current one",
            "| view memo stored over a current one", "| route hits run the whole way (check)",
            "view memo current but small", "| seen moving: buffer generation", "unmap generation",
            "imported-view epoch", "per-frame end"};
        u64 looked = 0;
        for (u32 k = 0; k < L::Lookups; ++k) {
            const u64 n = look_now[k] - seen_look[i][k];
            const u64 ticks = look_now[L::Lookups + k] - seen_look[i][L::Lookups + k];
            const u64 sampled = look_now[2 * L::Lookups + k] - seen_look[i][2 * L::Lookups + k];
            looked += n;
            if (k < L::kTimedLookups) {
                looks += fmt::format("{}{} {:.1f} ({:.3f} ms)", k ? "; " : "", look_names[k], double(n) / per,
                                     sampled ? ms(u64(double(ticks) * double(n) / double(sampled))) : 0.0);
            } else {
                looks += fmt::format("; {} {:.1f}", look_names[k], double(n) / per);
            }
        }
        seen_look[i] = look_now;
        if (looked != 0) {
            LOG_WARNING(Render_Vulkan, "FEAT-SGT-079 lookups, {} {} slot {} (a frame; ms inclusive, one in 16 "
                        "timed): {}",
                        kinds[kind < L::Kinds ? kind : 0],
                        owner == 0xff ? std::string{} : fmt::format("owner {}", owner), i, looks);
        }
    }
    ReportOrderedWork(slots, per, ticks_per_ns, op_ns, false); // FEAT-SGT-079 (ordered1)
    ReportFreeJobs(slots, per, ticks_per_ns, false); // FEAT-SGT-079 (free1)
    const auto cur_shared = flat_shared();
    std::array<u64, 3 * L::Kinds + L::Kinds * L::Kinds> ds{};
    for (u32 k = 0; k < ds.size(); ++k) ds[k] = cur_shared[k] - seen_shared[k];
    seen_shared = cur_shared;
    const u64 jobs_overlap = L::g_jobs.total.load(std::memory_order_relaxed);
    const u64 wait_overlap = L::g_waiting.total.load(std::memory_order_relaxed);
    // [waiter][holder] from 3 * Kinds: mapping (3) and other (0) waiters behind a recorder (1).
    const auto behind = [&](u32 waiter, u32 holder) { return ds[3 * L::Kinds + waiter * L::Kinds + holder]; };
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 lock time in {:.1f} s: {} frames; ms a frame: two or more recorders in a job at "
                "once {:.3f}, a thread waiting for `mutex` (one held it) {:.3f}; threads with no slot: mapping "
                "holds {:.3f} in {:.1f} holds, waits {:.3f} (behind recorders {:.3f}, the sequencer {:.3f}); other "
                "holds {:.3f} in {:.1f} holds, waits {:.3f} (behind recorders {:.3f}) | slots {} (refused {}); "
                "clock {:.2f} ticks/ns, read {:.1f} ns, atomic add {:.1f} ns; counting on the slot threads "
                "{:.4f} ms a frame",
                wall_ns / 1e9, frames, ms(jobs_overlap - since_jobs_overlap), ms(wait_overlap - since_wait_overlap),
                ms(ds[L::Kinds + L::KindMapping]), double(ds[2 * L::Kinds + L::KindMapping]) / per,
                ms(ds[L::KindMapping]), ms(behind(L::KindMapping, L::KindRecorder)),
                ms(behind(L::KindMapping, L::KindSequencer)), ms(ds[L::Kinds + L::KindOther]),
                double(ds[2 * L::Kinds + L::KindOther]) / per, ms(ds[L::KindOther]),
                ms(behind(L::KindOther, L::KindRecorder)), slots,
                L::g_slots_refused.load(std::memory_order_relaxed), ticks_per_ns, read_ns, op_ns,
                counting_ms_total);
    since = now;
    since_ticks = now_ticks;
    since_frames = frames_now;
    since_jobs_overlap = jobs_overlap;
    since_wait_overlap = wait_overlap;
}

// FEAT-SGT-079 (BUFMEMO, SHADGT_BUFFER_MEMO_ROUTE; the route memo is in BindBuffers).
int BufferRouteMode();
extern std::atomic<bool> g_buffer_route_arm;
extern std::atomic<u64> g_buffer_route_checked, g_buffer_route_differs;
namespace {
std::mutex g_buffer_route_threads_mutex;
std::vector<u64> g_buffer_route_threads; ///< handles of the threads that looked the memo up (mode 2)
} // namespace

void BufferRouteThread() {
#ifdef _WIN32
    const HANDLE handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, GetCurrentThreadId());
    if (!handle) return;
    std::scoped_lock lock{g_buffer_route_threads_mutex};
    g_buffer_route_threads.push_back(reinterpret_cast<u64>(handle));
#endif
}

// Once a frame (the thread that counts it, under `mutex`). Mode 2: the arm for the next frame, by
// the clock (even 10 s windows on); a frame counts for the arm it ran in, the first two of an arm
// left out. Recorder cycles are those of every thread that looked the memo up (any number).
// Every 10 s, for either mode: each arm's frames, frame ms mean and median and recorder Mcycles a
// frame, and the check (must be 0).
static void BufferRouteFrame() {
    const int mode = BufferRouteMode();
    if (mode == 0) [[likely]] {
        return;
    }
    using Clock = std::chrono::steady_clock;
    struct Arm {
        std::vector<double> ms;
        u64 cycles = 0;
    };
    static std::array<Arm, 2> arms;
    static Clock::time_point last{}, since{};
    static u64 last_cycles = 0;
    static int settled = 0;
    static bool ran_on = true; // the arm the frame that ends now ran in
    const auto now = Clock::now();
    u64 cycles = 0;
#ifdef _WIN32
    {
        std::scoped_lock lock{g_buffer_route_threads_mutex};
        for (const u64 handle : g_buffer_route_threads) {
            ULONG64 c = 0;
            if (QueryThreadCycleTime(reinterpret_cast<HANDLE>(handle), &c)) cycles += c;
        }
    }
#endif
    if (last != Clock::time_point{}) {
        if (settled >= 2) {
            arms[ran_on].ms.push_back(std::chrono::duration<double, std::milli>(now - last).count());
            arms[ran_on].cycles += cycles >= last_cycles ? cycles - last_cycles : 0;
        }
    } else {
        since = now;
    }
    const bool on = mode == 1 ||
        std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count() / 10 % 2 == 0;
    settled = on == ran_on ? std::min(settled + 1, 2) : 0;
    ran_on = on;
    g_buffer_route_arm.store(on, std::memory_order_relaxed);
    last = now;
    last_cycles = cycles;
    // Mode 2: on each change of window (one arm a line); mode 1: every 10 s.
    static u64 last_window = 0;
    const u64 window = u64(std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count() / 10);
    if (mode == 2 ? (last_window == 0 || window == last_window) : now - since < std::chrono::seconds{10}) {
        if (last_window == 0) last_window = window;
        return;
    }
    last_window = window;
    since = now;
    std::string text;
    for (int a = 1; a >= 0; --a) {
        auto& ms = arms[a].ms;
        if (ms.empty()) continue;
        double total = 0;
        for (const double v : ms) total += v;
        std::ranges::sort(ms);
        text += fmt::format("; arm {}: {} frames, ms a frame mean {:.3f} median {:.3f}, recorder Mcycles "
                            "a frame {:.2f}",
                            a ? "on" : "off", ms.size(), total / double(ms.size()), ms[ms.size() / 2],
                            double(arms[a].cycles) / 1e6 / double(ms.size()));
        ms.clear();
        arms[a].cycles = 0;
    }
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-079 (BUFMEMO) route memo (10 s, SHADGT_BUFFER_MEMO_ROUTE={}, now {}){}; check: "
                "hits run the whole way {}, differing {} (must be 0)",
                mode, on ? "on" : "off", text, g_buffer_route_checked.exchange(0),
                g_buffer_route_differs.exchange(0));
}

std::optional<NativeRenderer::Display> NativeRenderer::FindDisplay(const VideoCore::ImageInfo& info,
                                                                   vk::Format view_format,
                                                                   vk::Extent2D output_size) {
    Native::OrderedTiming::Scope ordered_timing{Native::OrderedTiming::FindDisplay}; // DIAG-SGT-023
    Native::LockTime::Lock lock{mutex, Native::LockTime::SiteOther}; // FEAT-SGT-079 (LOCKTIME)
    VersionSourceScope version_source{*this, VersionSource::Present}; // FEAT-SGT-079
    if (S3()) ResolveParkedEnds(-1, false); // FEAT-SGT-079 (S3): an owner that went quiet too
    CollectTemporalPictures(r.scheduler.GetWorkSemaphore()->KnownGpuTick());
    (void)A82CaptureAfterRace(); // Observe race even when target shader does not run.
    if (InPlaceSampled()) {
        for (u32 i = 0; i < in_place.pages.size(); ++i) {
            in_place.total[i] += in_place.pages[i].TakePageCount();
        }
        ++in_place.frames;
    }
    // PERF-GT7-044: this frame's pictures go back after the next global barrier.
    for (auto* entry : frame_writebacks) {
        if (std::ranges::find(writebacks, entry) == writebacks.end()) {
            writebacks.push_back(entry);
        }
    }
    frame_writebacks.clear();
    // Use one routing decision for all draws and the presentation of the same frame.
    const bool finished_wide_menu = center_wide_menu;
    const bool finished_title = g_gt7_title_page; // FEAT-GT7-204 (F04)
    // FIX-SGT-200: also on a screen taller than 16:9 (16:10, 4:3): the menus' 16:9 picture
    // goes between bars at the top and bottom instead of being stretched to the window's height
    // (the race camera's aspect is widened only for races, so menus are drawn for 16:9).
    static const bool fit_gt7_menus = [] {
        const char* setting = std::getenv("RYGT_ULTRAWIDE_MENUS");
        return Common::IsGt7() && RytyDisplayAspect() > 0.0f &&
               !(setting && setting[0] == '0');
    }();
    const u32 native_panel = RytyGt7MenuWidth(info.size.width, info.size.height);
    // FEAT-SGT-243: on a display taller than 16:9 the menus' panel has the display's width and
    // fewer rows (1920x1080 in a 1920x1200 buffer); on a wider one, the display's rows.
    const u32 native_rows = RytyGt7MenuHeight(info.size.width, info.size.height);
    center_wide_menu = native_panel ? RytyGt7MenuActive()
                                    : fit_gt7_menus && RytyGt7RaceHookInstalled() && !RytyGtsInRace();
    {
        // FEAT-GT7-204 (F04): a title frame is drawn and shown as a 16:9 screen (HudSplitNow, and the
        // whole display in the 16:9 middle below).
        const bool title = Gt7TitlePageAfter(frame);
        if (title != g_gt7_title_page) {
            static u32 lines = 0;
            if (lines < 24) {
                ++lines;
                std::fprintf(stderr, "[wide] FEAT-GT7-204 (F04): frame %llu %s\n",
                             static_cast<unsigned long long>(frame + 1),
                             title ? "a title frame: one 16:9 screen, the HUD not split off"
                                   : g_gt7_title_frame == ~0ull
                                         ? "no title seen, the wide menus start"
                                         : "the title is left, the wide menus go on");
                std::fflush(stderr);
            }
        }
        g_gt7_title_page = title;
        center_wide_menu |= title;
    }
    ++frame;
    if (Native::LockTime::On()) { // FEAT-SGT-079 (LOCKTIME)
        Native::LockTime::NoteFrame();
        ReportLockTime();
    } else if (Native::LockTime::FreeAsked() != '\0') [[unlikely]] { // FEAT-SGT-079 (free1)
        static bool told = false;
        if (!told) {
            told = true;
            LOG_WARNING(Render_Vulkan, "FEAT-SGT-079 free1: SHADGT_RECORDER_B_FREE is set but not in force: "
                                       "it counts only with SHADGT_RECORDER_B_LOCKTIME=1");
        }
    }
    BufferRouteFrame(); // FEAT-SGT-079 (BUFMEMO)
    if (HitsOn()) { // FEAT-SGT-079 (HITS): reads the last-use stamps below; the 10 s line
        HitReaderCheck();
        ReportHits();
    }
    BufferOrderFrame(); // PERF-SGT-120
    TrimIdleChunks();
    {
        std::scoped_lock watch_lock{fill_watch_mutex};
        const auto expired = registry->RecentFillRanges();
        for (const auto& [begin, end] : expired) {
            retired_watch_ranges.emplace_back(VideoCore::PageManager::GetPageAddr(begin),
                VideoCore::PageManager::GetNextPageAddr(end - 1));
        }
        retired_watch_ranges.insert(retired_watch_ranges.end(), fill_watched_ranges.begin(),
                                    fill_watched_ranges.end());
        fill_watched_ranges.clear();
        registry->ExpireRecentFills(frame);
    }
    shared_frame.store(frame, std::memory_order_relaxed); // OPT-010
    if (RyDiag::Enabled() && !AbOn()) {
        // DIAG-GT7-011: the recorder's stack samples of heavy frames (over 3,300 draws, as GT7's
        // pause menu) go to their own tag in recorder_profile.txt (2; the others 0).
        const u64 drawn = stats.draws >= draws_at_frame ? stats.draws - draws_at_frame : stats.draws;
        draws_at_frame = stats.draws;
        RyDiag::SetProfileTag(drawn > 3300 ? 2 : 0);
    }
    CheckOneOffs(); // DIAG-GT7-008
#ifdef SHADGT_DIAGNOSTICS
    CheckRaceMissing(); // PERF-GTS-493 (diagnostics builds only)
#endif
    // The game's render target there (its layout from the CB registers may differ in details
    // from the video out description), else an image of the display layout.
    // Merge (shadGT): GT7 looks its display up by its exact size, and shows the corner of a larger
    // PS4 Pro surface its own way (NEO-GT7-006/009 below); GT Sport takes a larger picture of the
    // same pitch and crops it (CropDisplay).
    const bool gt7_display = Common::IsGt7();
    Native::ImageEntry* entry =
        registry->FindExisting(info.guest_address, [&](const Native::ImageEntry& candidate) {
            if (gt7_display) {
                return !candidate.from_cpu && !candidate.info.props.is_depth &&
                       ((candidate.info.size.width == info.size.width &&
                         candidate.info.size.height == info.size.height) ||
                        (native_panel && candidate.info.size.width == native_panel &&
                         candidate.info.size.height == native_rows &&
                         candidate.info.pitch == info.pitch)) &&
                       candidate.info.num_bits == info.num_bits;
            }
            return !candidate.from_cpu && !candidate.info.props.is_depth &&
                   candidate.info.size.width >= info.size.width &&
                   candidate.info.size.height >= info.size.height &&
                   candidate.info.num_bits == info.num_bits && candidate.info.pitch == info.pitch &&
                   candidate.info.num_samples == 1 && candidate.info.resources.levels == 1 &&
                   candidate.info.resources.layers == 1;
        }, native_panel != 0); // A flip address can hold either logical size. Show its latest draw.
    // NEO-GT7-006: in the PS4 Pro mode GT7 draws its 3200x1800 picture into the top left corner of
    // a 3840x2160 surface, registered as 3200x1800 with a pitch of 3840: the display shows that
    // corner, copied below into an image of the display's size each frame. A lookup by the
    // registered size found nothing and showed guest memory the GPU never wrote: a black screen.
    // SHADGT_NEO_DISPLAY_CROP=0: as before.
    static const bool neo_display_crop = [] {
        const char* env = std::getenv("SHADGT_NEO_DISPLAY_CROP");
        return Common::IsGt7() && Libraries::Kernel::sceKernelIsNeoMode() != 0 &&
               !(env && env[0] == '0');
    }();
    Native::ImageEntry* corner_of = nullptr;
    if (neo_display_crop) {
        corner_of =
            registry->FindExisting(info.guest_address, [&](const Native::ImageEntry& candidate) {
                return !candidate.from_cpu && !candidate.info.props.is_depth && candidate.image &&
                       candidate.info.num_bits == info.num_bits &&
                       candidate.info.num_samples == 1 &&
                       candidate.info.size.width >= info.size.width &&
                       candidate.info.size.height >= info.size.height &&
                       (candidate.info.size.width > info.size.width ||
                        candidate.info.size.height > info.size.height);
            });
        // NEO-GT7-009: an image of the display's size at the address (the copy's destination
        // below, a render target since the first copy) is shown as it is only when it holds a
        // newer picture than the larger one. Looked up only when none existed, the corner was
        // copied until that destination was in use again; then the last copied frame stayed on
        // screen: the race ran behind the frozen loading screen. Write versions share one clock.
        if (corner_of && entry &&
            entry->write_version.load(std::memory_order_relaxed) >=
                corner_of->write_version.load(std::memory_order_relaxed)) {
            corner_of = nullptr;
        }
    }
    if (!entry) {
#ifdef SHADGT_DIAGNOSTICS // PERF-SGT-356: diagnostics builds only
        static std::atomic<u32> logged{};
        if (!corner_of && Sample(logged)) {
            LOG_WARNING(Render_Vulkan,
                        "NAT-103: nothing drew the display buffer {:#x} ({}x{}, {} bits) yet",
                        info.guest_address, info.size.width, info.size.height, info.num_bits);
        }
#endif
        entry = registry->Find(info, true, frame);
    }
    if (!entry || !entry->image) {
        return std::nullopt;
    }
    if (entry == corner_of) {
        corner_of = nullptr;
    }
    // An uncropped display returns the original entry without the crop path's
    // admission step. Refresh a dirty CPU-backed display before presentation too.
    ApplyRewrite(*entry);
    // (FEAT-GT7-204 (F04): a title frame's screen is the whole display, not the menus' panel in it.)
    const bool narrow_flip = native_panel &&
                             ((entry->info.size.width == native_panel &&
                               entry->info.size.height == native_rows) ||
                              (finished_wide_menu && !finished_title));
    const auto* source = CropDisplay(*entry, {narrow_flip ? native_panel : info.size.width,
                                             narrow_flip ? native_rows : info.size.height});
    if (!source) {
        return std::nullopt;
    }
    VideoCore::ImageViewInfo view_info{};
    view_info.format = view_format;
    view_info.mapping.a = AmdGpu::CompSwizzle::One; // as the presenter: no alpha blending
    const vk::ImageView view = View(*source, view_info, ViewUse::Sampled);
    if (!view) {
        return std::nullopt;
    }
    // A display buffer nothing drew into yet starts in the general layout too.
    if (InitsPending(Ctx().stream) || registry->HasPendingUploads()) { // FEAT-SGT-079 (S6): InitsPending
        Begin();
        PrepareImages();
    }
    if (corner_of) { // NEO-GT7-006 (GT7 only: source is entry there)
        Begin();
        GlobalBarrier();
        const vk::ImageSubresourceLayers layer{
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        };
        Ctx().stream.cmd.copyImage(vk::Image{Handle<VkImage_T>(corner_of->image->NativeHandle())},
                             vk::ImageLayout::eGeneral,
                             vk::Image{Handle<VkImage_T>(entry->image->NativeHandle())},
                             vk::ImageLayout::eGeneral,
                             vk::ImageCopy{.srcSubresource = layer,
                                           .dstSubresource = layer,
                                           .extent = {info.size.width, info.size.height, 1}});
        GlobalBarrier();
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 3) {
            LOG_WARNING(Render_Vulkan,
                        "NEO-GT7-006: display {:#x} shows the {}x{} corner of the {}x{} picture "
                        "drawn there ({} into {})",
                        info.guest_address, info.size.width, info.size.height,
                        corner_of->info.size.width, corner_of->info.size.height,
                        vk::to_string(corner_of->info.pixel_format),
                        vk::to_string(entry->info.pixel_format));
        }
    }
    ProbeDisplay(*source); // FIX-175 (diagnosis)
    if (capture_frame != ~u64{0} && capture_frame + 1 == frame) {
        CaptureImage(*source, capture_frame, "display"); // DIAG-212 (diagnosis)
    }
    WriteCaptures();      // DIAG-212 (diagnosis)
    StripFrameEnd();      // DIAG-173 (diagnosis)
    ReadDispatchProbes(); // DIAG-175 (diagnosis)
    ReadRefreshProbes();  // DIAG-179 (diagnosis)
    ReadRegionCompares(); // DIAG-211 (diagnosis)
    CheckStaleFlats();    // DIAG-237 (diagnosis)
    ProbeVolume();        // DIAG-180 (diagnosis)
    CheckSmallTextures(); // DIAG-182 (diagnosis)
    ReportProgramTextures(); // DIAG-184 (diagnosis)
    WatchHistoryRanges();    // DIAG-187 (diagnosis)
    // DIAG-174 (diagnosis, SHADGT_NATIVE_REUPLOAD=1): every texture the last frames used, not
    // made of targets, is uploaded from guest memory again before its next use (=2: only those
    // from 0x200000000 to 0x208000000, GT7's per-frame memory).
    static const int reupload = [] {
        const char* env = std::getenv("SHADGT_NATIVE_REUPLOAD");
        return env && *env ? std::atoi(env) : 0;
    }();
    if (reupload) {
        const VAddr lo = reupload == 2 ? 0x200000000 : 0;
        const VAddr hi = reupload == 2 ? 0x208000000 : ~VAddr{0};
        registry->ForEachOverlapping(lo, hi, [&](Native::ImageEntry& texture) {
            if (!texture.from_cpu || texture.info.guest_address < lo ||
                Native::UseBefore(texture, Native::StampIdle(frame, 2), Native::StampDisplay)) { // FEAT-SGT-079 (stamps1)
                return;
            }
            {
                std::scoped_lock lock{texture.sources_mutex};
                if (!texture.sources.empty()) {
                    return;
                }
            }
            registry->RequestUpload(texture);
        });
    }
    if (!draw_probes.empty() || probe_frame != 0) {
        LOG_WARNING(Render_Vulkan, "DIAG-170: frame {} shows {:#x}", frame - 1,
                    info.guest_address);
        ReadDrawProbes();
    }
    Splice();
    Display display{vk::Image{Handle<VkImage_T>(source->image->NativeHandle())}, view,
                    source->info.size.width, source->info.size.height};
    display.center_menu = native_panel ? (narrow_flip || finished_title) : finished_wide_menu;
    r.scheduler.EndRendering(); // WIDE-042: TakeFrame may blit
#ifndef NDEBUG
    // FIX-SGT-315: the bytes as the display's view reads them. An A8R8G8B8 display buffer is
    // drawn into an R8G8B8A8 picture and shown through a B8G8R8A8 view (GetFrameViewFormat):
    // read with the picture's own format, game-only screenshots (F1, F8, "shot") had red and blue
    // swapped.
    display.capture_format = r.instance.GetSupportedFormat(
        view_format, vk::FormatFeatureFlags2{source->backend_features});
    display.capture_transfer_src =
        bool(source->image->Desc().usage & Native::Rhi::ImageUsageTransferSrc);
#endif
    if (const auto shown =
            UiHires::TakeFrame(r.instance, r.scheduler.DirectCommandBuffer(), info.guest_address,
                               {display.width, display.height}, output_size, view_format,
                               display.image, vk::ImageLayout::eGeneral)) {
        display.output_view = shown->view;
        display.ui_layer = shown->ui;
        display.output_size = shown->size;
        display.dlss_scaled = shown->dlss;
        display.side_x0 = shown->side_x0;
        display.side_x1 = shown->side_x1;
    }
    if (!fsr_display_backend.empty()) {
        static u32 fsr_present_logged{};
        if (fsr_present_logged++ < 16)
            LOG_INFO(Render_Vulkan, "NATIVE-FSR: present clock {} reconstruction clock {} buffer {:#x} reconstructed buffer {:#x}",
                frame, fsr_display_frame, entry->info.guest_address, fsr_display_address);
    }
    if (fsr_display_frame + 1 == frame && fsr_display_address == entry->info.guest_address)
        display.upscaler = fsr_display_backend;
    // GT7-UW: the HUD drawn into this display in the frame just finished (frame counted it).
    if (HudSplitOn()) {
        const auto it = hud_layers.find(info.guest_address);
        // FEAT-GT7-204 (F06): not a HUD that lies under a later scene draw of that frame (see above).
        bool hud_under_scene = false;
        if (it != hud_layers.end() && it->second.clear_pending) {
            const auto over = g_gt7_scene_over.find(info.guest_address);
            hud_under_scene = over != g_gt7_scene_over.end() && over->second + 1 == frame;
        }
        if (it != hud_layers.end() && it->second.black && it->second.white &&
            it->second.hud_frame + 1 == frame && !hud_under_scene) {
            VideoCore::ImageViewInfo hud_view{};
            hud_view.format = view_format;
            display.hud_black = View(*it->second.black, hud_view, ViewUse::Sampled);
            display.hud_white = View(*it->second.white, hud_view, ViewUse::Sampled);
            display.temporal_images[0] = it->second.black;
            display.temporal_images[1] = it->second.white;
            display.hud_race = it->second.race_frame + 1 == frame;
        }
    }
    // DLSS-GT7-001: a result no draw came to replace stays the game's.
    temporal.pending_color = nullptr;
    temporal.pending_out = nullptr;
    if (temporal.swapped_out) {
        TemporalSwapOut(); // no tone mapping came: the result goes back as it was
    }
    // FIX-SGT-186: the temporal pass is matched against the picture shown, not the surface
    // it is cut from. In the PS4 Pro mode on a 1080p TV GT7 draws its display into a 3840x2160
    // surface and shows its 1920x1080 top left corner (CropDisplay, NEO-GT7-006), the size of
    // the race's temporal pass and of its depth and motion vectors; checked against the surface,
    // temporal DLSS gave up after 8 frames and ran on single frames for the whole run.
    const auto& shown_size = source->info.size;
    // DLSS-GT7-001: a frame left as the game drew it is shown from the prototype's own display
    // picture (the tone-mapped un-resolved scene), with the HUD pictures laid over it as in a
    // race. Without that picture the game's display is shown as it is, HUD and all.
    const bool mirror_frame =
        temporal.mirror_frame != ~u64{0} && temporal.mirror_frame + 1 == frame;
    bool raw_shown = false;
    if (mirror_frame && temporal.raw_display && temporal.raw_frame + 1 == frame &&
        temporal.raw_address == entry->info.guest_address &&
        temporal.raw_display->info.size.width == shown_size.width &&
        temporal.raw_display->info.size.height == shown_size.height) {
        if (const vk::ImageView raw = View(*temporal.raw_display, view_info, ViewUse::Sampled)) {
            display.image =
                vk::Image{Handle<VkImage_T>(temporal.raw_display->image->NativeHandle())};
            display.temporal_images[2] = temporal.raw_display;
            display.view = raw;
            raw_shown = true;
        }
    }
    if (mirror_frame && !raw_shown) {
        display.hud_black = vk::ImageView{};
        display.hud_white = vk::ImageView{};
    }
    // DLSS-GT7-001: a pass whose result is not the shown picture's size (a picture scaled before
    // it is shown; the PS4 Pro's crop is compared as shown, FIX-SGT-186) cannot give DLSS its
    // inputs, and
    // its replaced result would reach DLSS un-resolved as a single frame: after a few such frames
    // in a row the pass is left to the game for the run.
    if (temporal.frame + 1 == frame && temporal.result && !temporal.size_refused) {
        const bool same_size = temporal.result->info.size.width == shown_size.width &&
                               temporal.result->info.size.height == shown_size.height;
        temporal.size_mismatches = same_size ? 0 : temporal.size_mismatches + 1;
        if (temporal.size_mismatches >= 8) {
            temporal.size_refused = true;
            LOG_WARNING(Render_Vulkan,
                        "DLSS-GT7-001: the temporal pass's result is {}x{}, the display {}x{}: "
                        "left to the game for this run (classic DLSS)",
                        temporal.result->info.size.width, temporal.result->info.size.height,
                        shown_size.width, shown_size.height);
        }
    }
    // DLSS-GT7-001: the depth and motion vectors of the frame just finished, when it had the
    // game's temporal pass, its result was replaced (or drawn beside) and they are the display's
    // size.
    const bool replaced =
        temporal.replaced_frame != ~u64{0} && temporal.replaced_frame + 1 == frame;
    if (Gt7TemporalActive() && (!mirror_frame || raw_shown) &&
        (replaced || raw_shown) && temporal.frame + 1 == frame && temporal.depth &&
        temporal.motion && temporal.depth->info.size.width == shown_size.width &&
        temporal.depth->info.size.height == shown_size.height) {
        VideoCore::ImageViewInfo depth_info{};
        depth_info.format = vk::Format::eR32Sfloat;
        VideoCore::ImageViewInfo motion_info{};
        motion_info.format = vk::Format::eR16G16Sfloat;
        RytyUpscale::TemporalInputs inputs{};
        inputs.depth = vk::Image{Handle<VkImage_T>(temporal.depth->image->NativeHandle())};
        inputs.depth_view = View(*temporal.depth, depth_info, ViewUse::Sampled);
        inputs.depth_format = static_cast<vk::Format>(temporal.depth->image->Desc().format);
        inputs.motion = vk::Image{Handle<VkImage_T>(temporal.motion->image->NativeHandle())};
        inputs.motion_view = View(*temporal.motion, motion_info, ViewUse::Sampled);
        inputs.motion_format = static_cast<vk::Format>(temporal.motion->image->Desc().format);
        inputs.size = vk::Extent2D{shown_size.width, shown_size.height};
        inputs.jitter[0] = temporal.jitter[0];
        inputs.jitter[1] = temporal.jitter[1];
        inputs.mvec_scale[0] = temporal.mvec_scale[0];
        inputs.mvec_scale[1] = temporal.mvec_scale[1];
        inputs.reset = temporal.reset;
        // A menu frame whose interface went through DLSS: the display before its interface,
        // seen through the display's own view (same channel order as what DLSS gets).
        const auto& ui_scene = temporal.ui_scene[temporal.ui_scene_slot];
        if (ui_scene && temporal.ui_scene_frame + 1 == frame &&
            temporal.ui_scene_address == entry->info.guest_address &&
            ui_scene->info.size.width == shown_size.width &&
            ui_scene->info.size.height == shown_size.height &&
            RytyUpscale::TemporalUiMask().load(std::memory_order_relaxed)) {
            inputs.ui_scene_view = View(*ui_scene, view_info, ViewUse::Sampled);
            display.temporal_images[3] = ui_scene;
        }
        if (inputs.depth_view && inputs.motion_view) {
            display.temporal = inputs;
        }
    }
    VerifyMirrors(); // FIX-176 (diagnosis)
    EvictImages(); // (the display picture was just used: it stays)
    ReleaseUnusedWatches();
    return display;
}

} // namespace Vulkan
