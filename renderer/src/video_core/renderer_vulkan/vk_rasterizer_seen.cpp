// FEAT-SGT-080: the seen-draw selection (SHADGT_SEEN_SELECT=1; off by default).
//
// A draw GT7 issued last frame with the same identity tag (FEAT-SGT-079, SHADGT_DRAW_TAG_SEND), the
// same pipeline registers and the same resource descriptors but for their addresses takes the
// pipeline it was given then, without the pipeline cache's lookup (the lookup lock, the stage
// keys, the permutation search and the pipeline map). Only this draw's user data and flattened
// user data are made again: the recorder binds from them.
//
// A record holds the pipeline's keepalive, so the pipeline outlives it, and the stage infos it
// reads are pinned in the cache (SeenPin: retention keeps them in use). Records nobody hit for
// ten seconds are dropped, so retention can retire their pipelines. The cache's selection epoch
// (programs translated again, modules reloaded, programs dropped) and guest unmaps drop them all.
//
// SHADGT_SEEN_VERIFY=1: every hit also runs the full selection and counts differences (it draws
// with the full one). SHADGT_SEEN_STATS=1: a line every 5 s. SHADGT_SEEN_AB=<s>: phases of <s>
// seconds in cycles of off, on, off, on, verify for the whole run, with a line at each phase's end.
#include "video_core/renderer_vulkan/vk_rasterizer_internal.h"
#include "video_core/amdgpu/read_ahead_states.h"
#include "ryty_gpu/ryty_hdr_ui.h"
#include "shader_recompiler/frontend/fetch_shader.h"
#include "shader_recompiler/ir/passes/srt.h"
#include <intrin.h>
#include "video_core/renderer_vulkan/vk_kept_unit.h"

namespace Vulkan {

bool SeenPlainDraw(const AmdGpu::Regs& regs); // vk_rasterizer_ahead.cpp

namespace {

constexpr u32 SeenWays = 4;
constexpr u32 SeenBuckets = 8192;
constexpr u32 SeenStagesMax = 4;

/// One cache line per bucket: what the lookup compares first.
struct alignas(64) SeenBucket {
    std::array<u64, SeenWays> tag{};
    std::array<u64, SeenWays> state{};
};

/// The parts of a draw's inputs besides its registers, kept apart so a miss says which differed.
enum SeenPart : u32 { PartIdentity, PartBuffers, PartImages, PartSamplers, PartFetch, PartVertex, Parts };
using SeenParts = std::array<u64, Parts>;

struct alignas(64) SeenRecord {
    u64 inputs{};
    u64 epoch{};
    u64 last_use{}; ///< TSC
    const GraphicsPipeline* pipeline{};
    std::shared_ptr<const void> keepalive;
    std::array<const Shader::Info*, SeenStagesMax> infos{};
    std::array<u8, SeenStagesMax> hw{};
    std::array<u8, SeenStagesMax> sw{};
    /// The draw's own program addresses. A record's infos can be another copy of the same program
    /// (the lookup matches by code), whose pgm_base is not this draw's address.
    std::array<VAddr, SeenStagesMax> pgm{};
    u8 num_stages{};
    SeenParts parts{}; ///< read only when the inputs differ
};

enum SeenReason : u32 {
    SeenUntagged,
    SeenExcluded,    ///< quad list, hull stage, special draw
    SeenNewTag,      ///< no record with this tag (never seen, or its records were replaced)
    SeenState,       ///< records with this tag, none with these pipeline registers
    SeenEpoch,
    SeenProgram,     ///< a stage's program register no longer matches
    SeenGuard,       ///< the walker emptied a guarded descriptor
    SeenUnkeyable,   ///< a fetch shader without its parsed form, or a V# out of the user data
    SeenInIdentity,  ///< the stage infos differ
    SeenInBuffers,
    SeenInImages,
    SeenInSamplers,
    SeenInFetch,     ///< the fetch shader's address
    SeenInVertex,    ///< the vertex attributes' V#s
    SeenReasons,
};
constexpr std::array<const char*, SeenReasons> SeenReasonNames{
    "untagged", "excluded", "new-tag", "state", "epoch", "program", "guard", "unkeyable",
    "in-identity", "in-buffers", "in-images", "in-samplers", "in-fetch", "in-vertex"};

/// Why a missed draw's full selection was not stored.
enum SeenRefuse : u32 {
    RefuseNoPipeline, ///< no pipeline (not built yet, skipped, special draw)
    RefuseLegacy,     ///< the old renderer's translations
    RefuseQuad,
    RefusePresent,    ///< a stage's info and the selection's stages disagree
    RefuseStages,     ///< more than four stages
    RefuseGuarded,    ///< FIX-GT7-295's program
    RefuseNoLayout,   ///< a vertex stage whose fetch layout could not be had
    RefuseVsharpRange, ///< a vertex attribute's V# pointer outside the user data registers
    RefuseVsharpNull,
    RefuseKeepalive,
    RefuseNoStages,
    Refuses,
};
constexpr std::array<const char*, Refuses> SeenRefuseNames{
    "no-pipeline", "legacy", "quad", "present", "stages", "guarded", "no-layout", "vsharp-range", "vsharp-null", "keepalive", "no-stages"};

struct SeenStats {
    u64 draws{}, hits{}, recorded{}, not_recorded{}, rehashes{};
    u64 hit_ticks{}, miss_ticks{}, verified{}, verify_failed{}, verify_flat{}, verify_copy{};
    std::array<u64, SeenReasons> misses{};
    std::array<u64, Refuses> refused{};
    u64 not_canonical{}; ///< stored with infos other than the pipeline's own (counted only)
    u64 stand_in{};      ///< untagged draws given a stand-in tag
    std::array<u64, 3> excluded{}; ///< quad list, hull stage, not a plain draw
};

/// The descriptors a stage reads, as GetSharp reads them from a flattened user data buffer.
struct FlatView {
    const std::vector<u32>& flattened_ud_buf;
    VAddr pgm_base;
};

u64 Mix(u64 h, u64 v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return h * 0xff51afd7ed558ccdull;
}

u64 MixBytes(u64 h, const void* data, size_t size) {
    return XXH3_64bits_withSeed(data, size, h);
}

bool BufferBoundEmpty(const AmdGpu::Buffer& sharp) {
    constexpr u64 GpuAddressLimit = 1ULL << 40;
    const u64 base = sharp.base_address;
    const u64 size = sharp.GetSize();
    return sharp.num_records != 0 &&
           (base == 0 || (sharp.num_records != UINT32_MAX &&
                          (size >= GpuAddressLimit || base + size > GpuAddressLimit)));
}

/// A V# as its specialization reads it: not its address or size, only whether it is empty or
/// bound past the GPU's address space (StageSpecialization's IsBoundEmpty).
u64 MixBuffer(u64 h, AmdGpu::Buffer sharp) {
    const u64 cls = u64(sharp.base_address == 0) | u64(BufferBoundEmpty(sharp)) << 1;
    sharp.base_address = 0;
    sharp.num_records = 0;
    return MixBytes(Mix(h, cls), &sharp, sizeof(sharp));
}

/// A T# without its address (ImageSpecialization reads no address; whether it has one decides
/// whether it is a null image).
u64 MixImage(u64 h, AmdGpu::Image image) {
    const u64 cls = u64(image.base_address != 0);
    image.base_address = 0;
    return MixBytes(Mix(h, cls), &image, sizeof(image));
}

/// What of a stage, besides the registers, chooses its permutation: the info (and its identity),
/// its descriptors without addresses, and its fetch shader and vertex attribute V#s. False when
/// the stage cannot be keyed.
/// StageInputs: 0, or why the stage cannot be keyed.
enum : u32 { KeyOk, KeyNoLayout, KeyVsharpRange, KeyVsharpNull };

u32 StageInputs(SeenParts& parts, u32 sw, const Shader::Info& info, const std::vector<u32>& flat,
                 std::span<const u32> user_data, const Shader::Gcn::FetchShaderData* fetch) {
    parts[PartIdentity] = Mix(Mix(Mix(parts[PartIdentity], sw), reinterpret_cast<uintptr_t>(&info)),
                              info.identity);
    const FlatView view{flat, info.pgm_base};
    for (const auto& desc : info.buffers) {
        if (desc.IsSpecial()) continue;
        parts[PartBuffers] = MixBuffer(parts[PartBuffers], desc.GetSharp(view));
    }
    for (const auto& desc : info.images) {
        parts[PartImages] = MixImage(parts[PartImages], desc.GetSharp(view));
    }
    for (const auto& desc : info.fmasks) {
        parts[PartImages] = MixImage(parts[PartImages], desc.GetSharp(view));
    }
    for (const auto& desc : info.samplers) {
        const auto sampler = desc.GetSharp(view);
        parts[PartSamplers] = MixBytes(parts[PartSamplers], &sampler, sizeof(sampler));
    }
    if (info.tess_consts_dword_offset >= 0) {
        // A hull stage: the tessellation constants in guest memory choose the permutation (the
        // local stage's ls_stride, the hull's runtime info) and whether the draw is drawn
        // (SaneTessConstants). Read as Info::ReadTessConstants reads them, from this draw's user data.
        const u32 ptr_base = u32(info.tess_consts_ptr_base);
        const u32 offset = u32(info.tess_consts_dword_offset);
        AmdGpu::Buffer sharp{};
        if (ptr_base == Shader::IR::NumScalarRegs) {
            if (u64(offset) + sizeof(sharp) / 4 > user_data.size()) return KeyNoLayout;
            std::memcpy(&sharp, user_data.data() + offset, sizeof(sharp));
        } else {
            if (u64(ptr_base) + 2 > user_data.size()) return KeyNoLayout;
            const u64 table = (user_data[ptr_base] | u64(user_data[ptr_base + 1]) << 32) & 0xFFFFFFFFFFFFULL;
            if (table == 0) return KeyNoLayout;
            Common::CopyGuest(&sharp, reinterpret_cast<const u32*>(table) + offset, sizeof(sharp));
        }
        const VAddr base = sharp.base_address;
        Shader::TessellationDataConstantBuffer constants{};
#ifdef RYTY_GPU
        if (base == 0 || !Core::RytyMemory::IsGuestReadable(base, sizeof(constants))) return KeyNoLayout;
#else
        if (base == 0) return KeyNoLayout;
#endif
        Common::CopyGuest(&constants, reinterpret_cast<const void*>(base), sizeof(constants));
        parts[PartIdentity] = MixBytes(parts[PartIdentity], &constants, sizeof(constants));
    }
    if (info.has_fetch_shader) {
        if (!fetch || info.fetch_shader_sgpr_base + 1 >= user_data.size()) return KeyNoLayout;
        parts[PartFetch] = Mix(parts[PartFetch], user_data[info.fetch_shader_sgpr_base] |
                                                     u64(user_data[info.fetch_shader_sgpr_base + 1]) << 32);
        for (const auto& attrib : fetch->attributes) {
            if (u32(attrib.sgpr_base) + 1 >= user_data.size()) return KeyVsharpRange;
            // As Info::ReadUdReg reads it (the pointer in two user data registers).
            u64 address = user_data[attrib.sgpr_base] | u64(user_data[attrib.sgpr_base + 1]) << 32;
            address &= 0xFFFFFFFFFFFFULL;
            if (address == 0) return KeyVsharpNull;
            AmdGpu::Buffer sharp;
            Common::CopyGuest(&sharp, reinterpret_cast<const u32*>(address) + attrib.dword_offset,
                              sizeof(sharp));
            parts[PartVertex] = MixBuffer(parts[PartVertex], sharp);
        }
    }
    return KeyOk;
}

/// The fetch shader's address in a stage's user data (0: none or out of range).
u64 FetchAddress(const Shader::Info& info, std::span<const u32> user_data) {
    if (!info.has_fetch_shader || info.fetch_shader_sgpr_base + 1 >= user_data.size()) return 0;
    return (user_data[info.fetch_shader_sgpr_base] |
            u64(user_data[info.fetch_shader_sgpr_base + 1]) << 32) & 0xFFFFFFFFFFFFULL;
}

u64 FoldParts(const GraphicsPipeline* pipeline, const SeenParts& parts) {
    u64 h = Mix(0, reinterpret_cast<uintptr_t>(pipeline));
    for (const u64 part : parts) h = Mix(h, part);
    return h;
}
bool EnvOn(const char* name) {
    const char* value = std::getenv(name);
    return value && value[0] == '1';
}

} // namespace

struct Rasterizer::SeenTable {
    std::array<SeenBucket, SeenBuckets> buckets{};
    std::array<SeenRecord, SeenBuckets * SeenWays> records{};
    u64 state{};
    bool state_valid{};
    /// Fetch shader layouts by code address, for vertex stages without a translated layout
    /// (parsed once from guest code as the full lookup parses it at every draw; dropped at unmaps).
    tsl::robin_map<u64, Shader::Gcn::FetchShaderData> fetch_layouts;
    u64 fetch_unmaps{};
    u32 draws_since_tick{};
    u32 hits_unscanned{}; ///< hits the cache's scan cadence has not counted (NoteDrawsWithoutLookup)
    u64 last_tag{};       ///< the last tagged draw's tag (stand-in tags count from it)
    u32 since_tag{};
    std::chrono::steady_clock::time_point coarse_now{std::chrono::steady_clock::now()};
    std::chrono::steady_clock::time_point last_sweep{coarse_now};
    // Statistics (SHADGT_SEEN_STATS, SHADGT_SEEN_AB).
    SeenStats stats{};
    std::chrono::steady_clock::time_point window_start{coarse_now};
    u32 window_frames_start{};
    bool phase_on{true};
    bool verify_phase{}; ///< SHADGT_SEEN_AB: the fifth phase of each cycle verifies
    u32 phase_index{};

    // FEAT-SGT-081: the open unit and the units by key.
    tsl::robin_map<u64, std::unique_ptr<KeptUnit>> kept_units;
    tsl::robin_map<u64, u32> kept_ordinals; ///< units begun this frame, by first word
    u32 kept_frame{~0u};
    KeptUnit* open{};
    u32 open_pos{};
    u64 open_seq{};
    std::array<u64, 4> open_parts{};
    std::vector<u32> probe_regs; ///< the probe unit's registers last time
    u64 probe_key{};
    u64 units_closed{};
    struct KeptCounts {
        u64 units{}, draws{}, reuse{}, reuse_draws{}, keep{}, normal{}, untagged{}, full{};
        u64 repeat{}, repeat_draws{}; ///< units whose words are those of one of their last 4 times
        u64 repeat_last{};            ///< ... of their last time
        std::array<u64, 4> part_same{}; ///< units whose part is that of their last time
        // The probe: how a unit's first draw's user data and flattened words change.
        u64 ud_words{}, ud_changed{}, ud_far{}, flat_words{}, flat_changed{}, regs_changed{};
        std::unordered_map<s64, u64> ud_deltas;  ///< a changed word's step
        std::unordered_map<u32, u64> ud_slots;   ///< stage << 8 | slot of a changed word
        std::unordered_map<u32, u64> reg_index;  ///< a changed register (the probe unit)
        u64 word_ticks{};
    } kept{};
    KeptRecorderStats* recorder_base{}; ///< unused
    std::array<u64, 8 + 2 * KeptRecorderStats::Stamps + KeptRecorderStats::Taints> recorder_last{};
};

namespace {
/// A stage's fetch layout: its translated one, else the one parsed for its fetch shader's address
/// (parse: parse it now when not known, from the info's own user data, which is this draw's right
/// after its full selection).
/// FEAT-SGT-081 fed: the shader stages' user-data registers (SPI_SHADER_USER_DATA_{PS,VS,GS,ES,
/// HS,LS}_0..15). They are fed to a kept list through the flattened words, not compared.
constexpr std::array<u32, 6> KeptUserDataRegs{0x2C0C, 0x2C4C, 0x2C8C, 0x2CCC, 0x2D0C, 0x2D4C};
inline bool KeptIsUserDataReg(u32 reg) {
    for (const u32 base : KeptUserDataRegs) {
        if (reg >= base && reg < base + 16) return true;
    }
    return false;
}
template <class Regs>
u64 KeptMixRegs(u64 h, const Regs& regs) {
    u32 at = 0;
    for (const u32 base : KeptUserDataRegs) {
        if (base >= regs.size()) break;
        h = MixBytes(h, regs.data() + at, (base - at) * sizeof(u32));
        at = base + 16;
    }
    if (at < regs.size()) h = MixBytes(h, regs.data() + at, (regs.size() - at) * sizeof(u32));
    return h;
}
/// A register delta (RegsDelta::Collect: block, blocks, then 32 dwords a block) with the
/// user-data registers' values left out.
inline u64 KeptMixDelta(u64 h, std::span<const u32> delta) {
    static thread_local std::vector<u32> words;
    words.assign(delta.begin(), delta.end());
    for (size_t at = 0; at + 2 <= words.size();) {
        const u32 block = words[at];
        const size_t count = size_t{words[at + 1]} * 32;
        if (count > words.size() - at - 2) break;
        for (size_t i = 0; i < count; ++i) {
            if (KeptIsUserDataReg(u32(block * 32 + i))) words[at + 2 + i] = 0;
        }
        at += 2 + count;
    }
    return MixBytes(h, words.data(), words.size() * sizeof(u32));
}
/// What the resources' GetSharp read: the flattened words.
struct KeptFlatView {
    std::span<const u32> flattened_ud_buf;
    VAddr pgm_base;
};

const Shader::Gcn::FetchShaderData* SeenFetchOf(Rasterizer::SeenTable& t, const Shader::Info& info,
                                               std::span<const u32> user_data, bool parse) {
    if (!info.has_fetch_shader) return nullptr;
    if (const auto* own = info.translated_fetch_shader.get()) return own;
    const u64 address = FetchAddress(info, user_data);
    if (address == 0) return nullptr;
    if (const auto it = t.fetch_layouts.find(address); it != t.fetch_layouts.end()) {
        return &it->second;
    }
    if (!parse || FetchAddress(info, info.user_data) != address) return nullptr;
    Shader::Gcn::FetchShaderData data{};
    try {
        Common::RecoverableScope recoverable;
        if (!Shader::Gcn::ParseFetchShader(info, data)) return nullptr;
    } catch (const Common::RecoverableFailure&) {
        return nullptr;
    }
    return &t.fetch_layouts.emplace(address, std::move(data)).first->second;
}
} // namespace

bool Rasterizer::SeenSelectOn() {
    static const bool on = EnvOn("SHADGT_SEEN_SELECT");
    return on;
}

void Rasterizer::SeenWindow(SeenTable& t, bool force_line) {
    static const bool stats_on = EnvOn("SHADGT_SEEN_STATS");
    static const u32 ab_seconds = [] {
        const char* value = std::getenv("SHADGT_SEEN_AB");
        return value ? u32(std::strtoul(value, nullptr, 10)) : 0u;
    }();
    if (!stats_on && ab_seconds == 0) return;
    const auto now = t.coarse_now;
    const double seconds = std::chrono::duration<double>(now - t.window_start).count();
    const double window = ab_seconds ? double(ab_seconds) : 5.0;
    if (!force_line && seconds < window) return;
    const u32 frames_now = DebugState.GetFrameNum();
    const u32 frames = frames_now - t.window_frames_start;
    const auto& s = t.stats;
    static const double ticks_per_us = [] {
        const u64 tsc0 = __rdtsc();
        const auto t0 = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds{20});
        const u64 tsc1 = __rdtsc();
        const auto t1 = std::chrono::steady_clock::now();
        return double(tsc1 - tsc0) / std::chrono::duration<double, std::micro>(t1 - t0).count();
    }();
    const double per_frame = frames ? 1.0 / frames : 0.0;
    const u64 misses = s.draws - s.hits;
    std::string refused;
    for (u32 i = 0; i < Refuses; ++i) {
        refused += fmt::format(" {} {:.0f}", SeenRefuseNames[i], s.refused[i] * per_frame);
    }
    std::string reasons;
    for (u32 i = 0; i < SeenReasons; ++i) {
        reasons += fmt::format(" {} {:.0f}", SeenReasonNames[i], s.misses[i] * per_frame);
    }
    // Two lines, the numbers first (log readers cut long lines).
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-080: seen phase {} ({}) {:.2f} ms a frame, {} frames; a frame: draws "
                "{:.0f} hits {:.0f}; check {:.2f} us a hit, full {:.2f} us a miss, select {:.2f} ms; "
                "recorded {:.0f} not {:.0f} rehash {:.0f}; verified {} failed {} flat {}",
                t.phase_index, t.verify_phase ? "verify" : t.phase_on ? "on" : "off",
                frames ? seconds * 1000.0 / frames : 0.0, frames, s.draws * per_frame,
                s.hits * per_frame, s.hits ? s.hit_ticks / ticks_per_us / s.hits : 0.0,
                misses ? s.miss_ticks / ticks_per_us / misses : 0.0,
                (s.hit_ticks + s.miss_ticks) / ticks_per_us / 1000.0 * per_frame,
                s.recorded * per_frame, s.not_recorded * per_frame, s.rehashes * per_frame,
                s.verified, s.verify_failed, s.verify_flat);
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-080: seen phase {} why, a frame: misses {}; not recorded {}; not own infos "
                "{:.0f}",
                t.phase_index, reasons.empty() ? "" : reasons.substr(1),
                refused.empty() ? "" : refused.substr(1), s.not_canonical * per_frame);
    LOG_WARNING(Render_Vulkan,
                "FEAT-SGT-080: seen phase {} more, a frame: stand-in tags {:.0f}; excluded quad {:.0f} "
                "hull {:.0f} not plain {:.0f}; verify other program copy {}",
                t.phase_index, s.stand_in * per_frame, s.excluded[0] * per_frame,
                s.excluded[1] * per_frame, s.excluded[2] * per_frame, s.verify_copy);
    if (KeptOn()) {
        // FEAT-SGT-081: the units, and the recorder's counters since the last line.
        auto& g = g_kept_stats;
        std::array<u64, std::tuple_size_v<decltype(t.recorder_last)>> now_counts{};
        u32 n = 0;
        for (auto* c : {&g.reused_units, &g.reused_draws, &g.late, &g.stale, &g.kept,
                        &g.kept_draws, &g.tainted, &g.discarded}) {
            now_counts[n++] = c->load(std::memory_order_relaxed);
        }
        for (auto& c : g.stamp_failed) now_counts[n++] = c.load(std::memory_order_relaxed);
        for (auto& c : g.taint) now_counts[n++] = c.load(std::memory_order_relaxed);
        std::array<double, std::tuple_size_v<decltype(t.recorder_last)>> d{};
        for (u32 i = 0; i < n; ++i) d[i] = (now_counts[i] - t.recorder_last[i]) * per_frame;
        t.recorder_last = now_counts;
        const auto& k = t.kept;
        LOG_WARNING(Render_Vulkan,
                    "FEAT-SGT-081: kept phase {} a frame: units {:.1f} draws {:.0f} (not in units "
                    "{:.0f}, unreadable {:.1f}); repeats {:.1f} ({:.0f} draws, last {:.1f}; same regs {:.1f} pictures {:.1f} buffers {:.1f} rest {:.1f}); verdicts reuse {:.1f} ({:.0f} draws) keep {:.1f} normal {:.1f}; "
                    "recorder: reused {:.1f} units {:.0f} draws, late {:.1f}, stale {:.1f}, kept "
                    "{:.1f} ({:.0f} draws), tainted {:.1f}, discarded {:.1f}; words {:.2f} ms",
                    t.phase_index, k.units * per_frame, k.draws * per_frame,
                    k.untagged * per_frame, k.full * per_frame, k.repeat * per_frame,
                    k.repeat_draws * per_frame, k.repeat_last * per_frame,
                    k.part_same[0] * per_frame, k.part_same[1] * per_frame,
                    k.part_same[2] * per_frame, k.part_same[3] * per_frame,
                    k.reuse * per_frame, k.reuse_draws * per_frame,
                    k.keep * per_frame, k.normal * per_frame, d[0], d[1], d[2], d[3], d[4], d[5],
                    d[6], d[7], k.word_ticks / ticks_per_us / 1000.0 * per_frame);
        static constexpr const char* StampNames[] = {"images", "buffers", "views", "samplers",
                                                     "uploads", "entries", "ranges", "other",
                                                     "busy", "shape", "direct", "size"};
        static constexpr const char* TaintNames[] = {
            "splice", "not-ring", "mirror", "upload", "sources", "writeback", "writes", "snapshot",
            "query", "texel-view", "feedback", "hud", "leases", "other", "exact", "feed"};
        std::string stamps, taints;
        for (u32 i = 0; i < KeptRecorderStats::Stamps; ++i) {
            stamps += fmt::format(" {} {:.1f}", StampNames[i], d[8 + i]);
        }
        for (u32 i = 0; i < KeptRecorderStats::Taints; ++i) {
            if (d[8 + KeptRecorderStats::Stamps + i] != 0)
                taints += fmt::format(" {} {:.1f}", TaintNames[i], d[8 + KeptRecorderStats::Stamps + i]);
        }
        LOG_WARNING(Render_Vulkan, "FEAT-SGT-081: kept phase {} why, a frame: stamps failed{}; taints{}",
                    t.phase_index, stamps, taints.empty() ? " none" : taints);
        {
            const auto top = [](const auto& map, size_t n) {
                std::vector<std::pair<s64, u64>> v(map.begin(), map.end());
                std::ranges::sort(v, [](auto& a, auto& b) { return a.second > b.second; });
                std::string s;
                for (size_t i = 0; i < std::min(n, v.size()); ++i) {
                    s += fmt::format(" {:#x}:{:.1f}", v[i].first, double(v[i].second));
                }
                return s;
            };
            LOG_WARNING(Render_Vulkan,
                        "FEAT-SGT-081: kept probe phase {} a frame: ud words {:.1f} changed {:.1f} "
                        "far {:.1f}; flat words {:.1f} changed {:.1f}; probe regs changed {:.1f}",
                        t.phase_index, k.ud_words * per_frame, k.ud_changed * per_frame,
                        k.ud_far * per_frame, k.flat_words * per_frame,
                        k.flat_changed * per_frame, k.regs_changed * per_frame);
            LOG_WARNING(Render_Vulkan, "FEAT-SGT-081: kept probe phase {} steps (all frames):{}",
                        t.phase_index, top(k.ud_deltas, 12));
            LOG_WARNING(Render_Vulkan,
                        "FEAT-SGT-081: kept probe phase {} slots (stage<<8|slot):{}; regs:{}",
                        t.phase_index, top(k.ud_slots, 10), top(k.reg_index, 10));
        }
        t.kept = {};
    }
    t.stats = {};
    t.window_start = now;
    t.window_frames_start = frames_now;
    if (ab_seconds) {
        ++t.phase_index;
        // A cycle of five: off, on, off, on, verify, repeated for the whole run.
        const u32 in_cycle = t.phase_index % 5;
        t.phase_on = in_cycle == 1 || in_cycle == 3 || in_cycle == 4;
        t.verify_phase = in_cycle == 4;
    }
}

void Rasterizer::SeenTick(SeenTable& t) {
    using namespace std::chrono;
    pipeline_cache.SeenHousekeeping(t.hits_unscanned);
    t.hits_unscanned = 0;
    t.draws_since_tick = 0;
    t.coarse_now = steady_clock::now();
    SeenWindow(t, false);
    if (t.coarse_now - t.last_sweep < seconds{2}) return;
    t.last_sweep = t.coarse_now;
    // Records nobody hit for about ten seconds let their pipelines go.
    const u64 tsc = __rdtsc();
    static const u64 stale_ticks = [] {
        const u64 tsc0 = __rdtsc();
        std::this_thread::sleep_for(milliseconds{10});
        return (__rdtsc() - tsc0) * 1000; // ten seconds
    }();
    for (u32 b = 0; b < SeenBuckets; ++b) {
        for (u32 w = 0; w < SeenWays; ++w) {
            auto& rec = t.records[b * SeenWays + w];
            if (t.buckets[b].tag[w] != 0 && tsc - rec.last_use > stale_ticks) {
                t.buckets[b].tag[w] = 0;
                rec.keepalive.reset();
                rec.pipeline = nullptr;
            }
        }
    }
    // The infos the live records read stay pinned in the cache (retention keeps them); the
    // dropped records' infos are let go.
    std::vector<const Shader::Info*> pins;
    for (u32 b = 0; b < SeenBuckets; ++b) {
        for (u32 w = 0; w < SeenWays; ++w) {
            if (t.buckets[b].tag[w] == 0) continue;
            const auto& rec = t.records[b * SeenWays + w];
            pins.insert(pins.end(), rec.infos.begin(), rec.infos.begin() + rec.num_stages);
        }
    }
    pipeline_cache.SeenRepin(std::move(pins));
}

// ---- FEAT-SGT-081: kept units, on the command processor ----

bool Rasterizer::KeptOn() {
    static const bool on = SeenSelectOn() && EnvOn("SHADGT_KEPT_UNITS");
    return on;
}

namespace {
constexpr u32 KeptMaxLength = 192;  ///< draws in a unit at most (a list is run at 512 commands)
constexpr u32 KeptMinLength = 2;    ///< shorter units are not kept (two list starts each)
constexpr u32 KeptMaxUnits = 8192;  ///< units known at most
constexpr u32 KeptQuietAfter = 8;   ///< occurrences in a row without a match: not kept for a while
constexpr u32 KeptQuietUnits = 600; ///< occurrences of the unit it is not kept for
} // namespace

KeptUnit* Rasterizer::KeptClose() {
    if (!seen_table || !seen_table->open) return nullptr;
    auto& t = *seen_table;
    KeptUnit& u = *t.open;
    t.open = nullptr;
    const u32 length = t.open_pos;
    const u64 seq = Mix(t.open_seq, length);
    ++t.units_closed;
    ++t.kept.units;
    u32 result = KeptNormal;
    const bool repeat = std::ranges::find(u.last_seqs, seq) != u.last_seqs.end();
    if (u.last_seqs[(u.occ + 3) & 3] == seq) ++t.kept.repeat_last;
    u.last_seqs[u.occ & 3] = seq;
    for (u32 i = 0; i < 4; ++i) {
        const u64 part = Mix(t.open_parts[i], length);
        if (u.last_parts[i] == part) ++t.kept.part_same[i];
        u.last_parts[i] = part;
    }
    if (repeat) {
        ++t.kept.repeat;
        t.kept.repeat_draws += length;
    }
    for (u32 i = 0; i < KeptUnit::Copies; ++i) {
        if (u.copy_seq[i].load(std::memory_order_acquire) == seq) {
            result = 1 + i;
            break;
        }
    }
    if (result != KeptNormal) {
        u.unmatched_in_row = 0;
        ++t.kept.reuse;
        t.kept.reuse_draws += length;
    } else {
        // Quiet only for units whose words keep changing.
        if (repeat) {
            u.unmatched_in_row = 0;
        } else if (++u.unmatched_in_row >= KeptQuietAfter) {
            u.unmatched_in_row = 0;
            u.quiet_until = u.occ + KeptQuietUnits;
        }
        if (repeat && length >= KeptMinLength && u.occ >= u.quiet_until) {
            result = KeptKeep;
            ++t.kept.keep;
        } else {
            ++t.kept.normal;
        }
    }
    u.repeated = repeat;
    u.keep_hint.store(repeat && length >= KeptMinLength && u.occ + 1 >= u.quiet_until,
                      std::memory_order_relaxed);
    u.length.store(length, std::memory_order_relaxed);
    u.verdict_seq[u.occ & 3].store(seq, std::memory_order_relaxed);
    u.verdict.store(u64(u.occ) << 8 | result, std::memory_order_release);
    return &u;
}

KeptTag Rasterizer::KeptNoteDraw(const SelectedPipeline* selected, std::span<const u32> delta,
                                 bool eligible, KeptUnit*& closed) {
    closed = nullptr;
    if (!seen_table) return {};
    auto& t = *seen_table;
    const u32 frame = DebugState.GetFrameNum();
    if (frame != t.kept_frame) {
        closed = KeptClose();
        t.kept_frame = frame;
        t.kept_ordinals.clear();
    }
    const auto& regs = liverpool->DrawRegs();
    eligible = eligible && t.phase_on && !t.verify_phase && selected && selected->pipeline &&
               !selected->is_compute && !selected->is_quad_list && !selected->indirect &&
               regs.primitive_type != AmdGpu::PrimitiveType::QuadList &&
               !regs.stage_enable.hs_en && SeenPlainDraw(regs);
    if (!eligible || (t.open && t.open_pos >= KeptMaxLength)) {
        if (KeptUnit* ended = KeptClose()) {
            // Two ends at once (a frame's end and this one) can't happen: the frame's closed it.
            closed = ended;
        }
        if (!eligible) {
            ++t.kept.untagged;
            return {};
        }
    }
    static const bool stats_on = EnvOn("SHADGT_SEEN_STATS") || std::getenv("SHADGT_SEEN_AB");
    const u64 start = stats_on ? __rdtsc() : 0;
    const bool first = t.open == nullptr;
    // A unit's name: its first draw's pipeline and programs, and how many units began so before
    // it in this frame (the same frame after frame, whatever its draws' values).
    u64 name = 0;
    if (first) {
        name = Mix(0x83, reinterpret_cast<uintptr_t>(selected->pipeline));
        for (u32 sw = 0; sw < Shader::MaxStageTypes; ++sw) {
            if (selected->stages[sw].present) name = Mix(name, selected->stages[sw].pgm_base);
        }
        if (t.kept_units.size() >= KeptMaxUnits &&
            !t.kept_units.contains(Mix(name, t.kept_ordinals[name]))) {
            ++t.kept_ordinals[name];
            ++t.kept.untagged;
            return {};
        }
    }
    if (first) {
        const u32 ordinal = t.kept_ordinals[name]++;
        const u64 key = Mix(name, ordinal);
        auto& slot = t.kept_units[key];
        if (!slot) {
            slot = std::make_unique<KeptUnit>();
            slot->key = key;
        }
        t.open = slot.get();
        ++t.open->occ;
        t.open_pos = 0;
        t.open_seq = 0x81;
        t.open_parts = {0x81, 0x81, 0x81, 0x81};
        t.open->feed[t.open->occ & 3].clear();
    }
    KeptUnit& open_unit = *t.open;
    // FEAT-SGT-081 fed: the draw's word holds only what its recorded commands bake in. The
    // user-data registers and each stage's flattened words are not in it: they are fed to a kept
    // list (rewritten in its upload memory) and so may change. What the list binds from them is
    // in it: pictures, samplers, buffers bound by descriptor (their V# in full), buffers read
    // through the direct table (their V# without the base, which is fed), the vertex V#s and the
    // draw offsets. Each part is also counted on its own, to tell which one changes.
    const bool exact = open_unit.exact.load(std::memory_order_relaxed);
    const u64 part_regs = first ? KeptMixRegs(0x81, regs.reg_array)
                                : KeptMixDelta(0x82, delta);
    u64 part_pictures = 0x91, part_buffers = 0x92, part_rest = 0x93;
    part_rest = Mix(part_rest, reinterpret_cast<uintptr_t>(selected->pipeline) | u64(exact));
    auto& feed = open_unit.feed[open_unit.occ & 3];
    const size_t feed_draw = feed.size();
    feed.push_back(0);
    const auto& stages = selected->pipeline->GetStages();
    for (u32 sw = 0; sw < Shader::MaxStageTypes; ++sw) {
        const auto& stage = selected->stages[sw];
        if (!stage.present) continue;
        part_rest = Mix(part_rest, sw | u64(stage.pgm_base) << 8);
        const Shader::Info* info = sw < stages.size() ? stages[sw] : nullptr;
        ++feed[feed_draw];
        feed.push_back(sw);
        feed.push_back(u32(stage.flattened.size()));
        feed.insert(feed.end(), stage.flattened.begin(), stage.flattened.end());
        const size_t feed_buffers = feed.size();
        feed.push_back(0);
        if (!info) {
            part_rest = Mix(part_rest, __rdtsc()); // can't be compared: never the same
            continue;
        }
        const KeptFlatView view{std::span<const u32>{stage.flattened.data(), stage.flattened.size()},
                                stage.pgm_base};
        for (const auto& image : info->images) {
            const auto sharp = image.GetSharp(view);
            part_pictures = MixBytes(part_pictures, &sharp, sizeof(sharp));
        }
        for (const auto& sampler : info->samplers) {
            const auto sharp = sampler.GetSharp(view);
            part_pictures = MixBytes(part_pictures, &sharp, sizeof(sharp));
        }
        for (const auto& fmask : info->fmasks) {
            const auto sharp = fmask.GetSharp(view);
            part_pictures = MixBytes(part_pictures, &sharp, sizeof(sharp));
        }
        for (u32 slot = 0; slot < info->buffers.size(); ++slot) {
            const auto& desc = info->buffers[slot];
            if (desc.IsSpecial()) {
                part_buffers = Mix(part_buffers, 0x51 | u64(desc.buffer_type) << 8);
                continue;
            }
            auto sharp = desc.GetSharp(view);
            if (desc.IsDirectEligible()) {
                const u64 base = sharp.base_address;
                const u64 size = sharp.GetSize();
                ++feed[feed_buffers];
                feed.push_back(slot);
                feed.push_back(u32(base));
                feed.push_back(u32(base >> 32));
                feed.push_back(u32(size));
                feed.push_back(u32(size >> 32));
                if (!exact) sharp.base_address = 0;
            }
            part_buffers = MixBytes(part_buffers, &sharp, sizeof(sharp));
        }
        if (info->has_fetch_shader) {
            const std::span<const u32> ud{stage.user_data.data(), stage.num_user_data};
            const auto* fetch = SeenFetchOf(t, *info, ud, false);
            if (!fetch) {
                part_rest = Mix(part_rest, __rdtsc());
                ++t.kept.full;
                continue;
            }
            for (const s8 sgpr : {fetch->vertex_offset_sgpr, fetch->instance_offset_sgpr}) {
                part_rest = Mix(part_rest, sgpr >= 0 && u32(sgpr) < ud.size() ? ud[sgpr] : ~0u);
            }
            for (const auto& attrib : fetch->attributes) {
                if (u32(attrib.sgpr_base) + 1 >= ud.size()) {
                    part_rest = Mix(part_rest, __rdtsc());
                    ++t.kept.full;
                    break;
                }
                u64 address = ud[attrib.sgpr_base] | u64(ud[attrib.sgpr_base + 1]) << 32;
                address &= 0xFFFFFFFFFFFFULL;
                if (address == 0) continue;
                std::array<u32, 4> sharp{};
                Common::CopyGuest(sharp.data(),
                                  reinterpret_cast<const u32*>(address) + attrib.dword_offset,
                                  sizeof(sharp));
                part_rest = MixBytes(part_rest, sharp.data(), sizeof(sharp));
            }
        }
    }
#ifdef RYTY_GPU
    part_rest = Mix(part_rest, u64(Ryty::g_hdr_output.load(std::memory_order_relaxed)) |
                                   u64(Ryty::g_ui_layer_ready.load(std::memory_order_relaxed)) << 1 |
                                   u64(RytyGhost::ShouldSmooth(regs)) << 2);
#endif
    u64 word = Mix(Mix(part_regs, part_pictures), Mix(part_buffers, part_rest));
    const u64 part_ud = part_pictures, part_flat = part_buffers;
    t.open_seq = Mix(t.open_seq, word);
    t.open_parts[0] = Mix(t.open_parts[0], part_regs);
    t.open_parts[1] = Mix(t.open_parts[1], part_ud);
    t.open_parts[2] = Mix(t.open_parts[2], part_flat);
    t.open_parts[3] = Mix(t.open_parts[3], part_rest);
    ++t.kept.draws;
    if (stats_on) t.kept.word_ticks += __rdtsc() - start;
    return KeptTag{t.open, t.open_pos++, t.open->occ};
}
Rasterizer::SelectedPipelinePtr Rasterizer::SelectSeenAhead(u64 tag, bool& regs_written) {
    if (!seen_table) {
        // Lives as long as the rasterizer (the process): it holds pipeline keepalives, which the
        // pipeline cache's own teardown never waits for.
        seen_table = new SeenTable{};
        if (std::getenv("SHADGT_SEEN_AB")) seen_table->phase_on = false;
    }
    auto& t = *seen_table;
    if (const u64 unmaps = g_guest_unmaps.load(std::memory_order_acquire); unmaps != t.fetch_unmaps) {
        t.fetch_layouts.clear();
        t.fetch_unmaps = unmaps;
    }
    // A stage's fetch layout: its translated one, else the one parsed for its fetch shader's
    // address (parse: parse it now when not known, from the info's own user data, which is this
    // draw's right after its full selection).
    const auto fetch_of = [&](const Shader::Info& info, std::span<const u32> user_data,
                              bool parse) -> const Shader::Gcn::FetchShaderData* {
        return SeenFetchOf(t, info, user_data, parse);
    };
    [[maybe_unused]] const auto fetch_of_old = [&](const Shader::Info& info, std::span<const u32> user_data,
                              bool parse) -> const Shader::Gcn::FetchShaderData* {
        if (!info.has_fetch_shader) return nullptr;
        if (const auto* own = info.translated_fetch_shader.get()) return own;
        const u64 address = FetchAddress(info, user_data);
        if (address == 0) return nullptr;
        if (const auto it = t.fetch_layouts.find(address); it != t.fetch_layouts.end()) {
            return &it->second;
        }
        if (!parse || FetchAddress(info, info.user_data) != address) return nullptr;
        Shader::Gcn::FetchShaderData data{};
        try {
            Common::RecoverableScope recoverable;
            if (!Shader::Gcn::ParseFetchShader(info, data)) return nullptr;
        } catch (const Common::RecoverableFailure&) {
            return nullptr;
        }
        return &t.fetch_layouts.emplace(address, std::move(data)).first->second;
    };
    static const bool stats_on = EnvOn("SHADGT_SEEN_STATS") || std::getenv("SHADGT_SEEN_AB");
    static const bool verify_env = EnvOn("SHADGT_SEEN_VERIFY");
    const bool verify = verify_env || t.verify_phase;
    const u64 start = stats_on ? __rdtsc() : 0;
    const auto& regs = liverpool->DrawRegs();
    const auto miss = [&](SeenReason reason) {
        ++t.stats.misses[reason];
        return reason;
    };
    if (++t.draws_since_tick >= 64) SeenTick(t);
    if (stats_on) ++t.stats.draws;
    if (!t.phase_on) {
        auto full = SelectPipelineAhead();
        if (stats_on) t.stats.miss_ticks += __rdtsc() - start;
        return full;
    }
    // An untagged draw (from a call site without an identity stub) gets a stand-in tag: the last
    // tagged draw's tag and how many draws came after it. Stable while the game's draw order is;
    // a wrong one only misses (the record still checks state, programs and inputs).
    // SHADGT_SEEN_STAND_IN=0: untagged draws take the full selection, as before.
    static const bool stand_in = [] {
        const char* v = std::getenv("SHADGT_SEEN_STAND_IN");
        return !(v && v[0] == '0');
    }();
    if (tag != 0) {
        t.last_tag = tag;
        t.since_tag = 0;
    } else if (stand_in) {
        tag = 0xFull << 44 | (Mix(t.last_tag, ++t.since_tag) & ((1ull << 44) - 1)) | 1;
        if (stats_on) ++t.stats.stand_in;
    }
    const bool quad = regs.primitive_type == AmdGpu::PrimitiveType::QuadList;
    // SHADGT_SEEN_HULL=0: tessellated draws take the full selection, as before.
    static const bool seen_hull = [] {
        const char* v = std::getenv("SHADGT_SEEN_HULL");
        return !(v && v[0] == '0');
    }();
    const bool hull = !quad && regs.stage_enable.hs_en && !seen_hull;
    if (tag == 0 || quad || hull || !SeenPlainDraw(regs)) {
        if (tag != 0 && stats_on) ++t.stats.excluded[quad ? 0 : hull ? 1 : 2];
        miss(tag == 0 ? SeenUntagged : SeenExcluded);
        auto full = SelectPipelineAhead();
        if (stats_on) t.stats.miss_ticks += __rdtsc() - start;
        return full;
    }
    // SHADGT_SEEN_REHASH=1: the registers are hashed at every draw (to time it, or to rule out a
    // register write that bypassed MarkRegs).
    static const bool always_rehash = EnvOn("SHADGT_SEEN_REHASH");
    if (regs_written || !t.state_valid || always_rehash) {
        t.state = AmdGpu::ReadAheadStates::PipelineStateHash(
            std::span<const u32>{regs.reg_array.data(), regs.reg_array.size()});
        t.state_valid = true;
        regs_written = false;
        ++t.stats.rehashes;
    }
    u64 state = t.state;
#ifdef RYTY_GPU
    state = Mix(state, u64(Ryty::g_hdr_output.load(std::memory_order_relaxed)) |
                           u64(Ryty::g_ui_layer_ready.load(std::memory_order_relaxed)) << 1 |
                           u64(RytyGhost::ShouldSmooth(regs)) << 2);
#endif
    const u64 epoch = pipeline_cache.SelectionEpoch() << 32 ^
                      g_guest_unmaps.load(std::memory_order_acquire);
    const u32 b = u32((tag * 0x9E3779B97F4A7C15ull) >> 51) & (SeenBuckets - 1);
    auto& bucket = t.buckets[b];

    auto snapshot = selected_recycler.Take();
    if (!snapshot) snapshot = std::make_unique<SelectedPipeline>();
    SelectedPipeline& selected = *snapshot;
    SeenReason reason = SeenNewTag;
    for (u32 w = 0; w < SeenWays; ++w) {
        if (bucket.tag[w] != tag) continue;
        if (bucket.state[w] != state) {
            if (reason == SeenNewTag) reason = SeenState;
            continue;
        }
        auto& rec = t.records[b * SeenWays + w];
        if (rec.epoch != epoch) {
            reason = SeenEpoch;
            continue;
        }
        // This draw's user data and flattened user data, through the recorded stages' walkers.
        for (auto& stage : selected.stages) {
            stage.present = false;
            stage.seed.reset();
        }
        SeenParts parts{};
        bool ok = true;
        for (u32 i = 0; i < rec.num_stages && ok; ++i) {
            const Shader::Info& info = *rec.infos[i];
            const auto* pgm = regs.ProgramForStage(rec.hw[i]);
            if (!pgm || pgm->Address<VAddr>() != rec.pgm[i]) {
                reason = SeenProgram;
                ok = false;
                break;
            }
            auto& out = selected.stages[rec.sw[i]];
            out.present = true;
            out.pgm_base = info.pgm_base;
            out.num_user_data = static_cast<u32>(info.user_data.size());
            std::copy_n(pgm->user_data.begin(), out.num_user_data, out.user_data.begin());
            const size_t flat_dw = info.srt_info.flattened_bufsize_dw;
            if (flat_dw < out.num_user_data) {
                reason = SeenUnkeyable;
                ok = false;
                break;
            }
            // Zeroed, not resized: words the walker leaves keep no earlier draw's values (a kept
            // unit's words compare them, FEAT-SGT-081).
            out.flattened.assign(flat_dw, 0);
            std::memcpy(out.flattened.data(), out.user_data.data(), out.num_user_data * 4);
            if (info.srt_info.walker_func) {
                static thread_local std::vector<u64> sources;
                sources.assign(flat_dw, 0);
                info.srt_info.walker_func(out.user_data.data(), out.flattened.data(),
                                          sources.data());
                if (sources[Shader::SrtWalkerGuardEmptied] != 0) {
                    reason = SeenGuard;
                    ok = false;
                    break;
                }
            }
            const std::span<const u32> ud{out.user_data.data(), out.num_user_data};
            if (StageInputs(parts, rec.sw[i], info, out.flattened, ud, fetch_of(info, ud, false)) != KeyOk) {
                reason = SeenUnkeyable;
                ok = false;
            }
        }
        if (!ok) continue;
        if (FoldParts(rec.pipeline, parts) != rec.inputs) {
            reason = SeenInIdentity;
            for (u32 part = 0; part < Parts; ++part) {
                if (parts[part] != rec.parts[part]) {
                    reason = SeenReason(SeenInIdentity + part);
                    break;
                }
            }
            continue;
        }
        // Hit.
        selected.is_compute = false;
        selected.compute = nullptr;
        selected.is_quad_list = false;
        selected.indirect = false;
        selected.vertex_sgpr_offset = 0;
        selected.instance_sgpr_offset = 0;
        selected.quad_tess_pipeline = nullptr;
        selected.pipeline = rec.pipeline;
        selected.keepalive[0] = rec.keepalive;
        selected.keepalive[1].reset();
        selected.keepalive[2].reset();
        rec.last_use = __rdtsc();
        rec.pipeline->NoteRetentionUse(t.coarse_now);
        ++t.hits_unscanned;
        if (stats_on) {
            ++t.stats.hits;
            t.stats.hit_ticks += __rdtsc() - start;
        }
        if (verify) {
            ++t.stats.verified;
            auto full = SelectPipelineAhead();
            const bool same = full && full->pipeline == selected.pipeline &&
                              std::ranges::all_of(std::views::iota(0u, u32(Shader::MaxStageTypes)),
                                                  [&](u32 s) {
                                                      const auto& a = full->stages[s];
                                                      const auto& c = selected.stages[s];
                                                      return a.present == c.present &&
                                                             (!a.present || a.num_user_data == c.num_user_data);
                                                  });
            // Same pipeline and stages, but another copy of a stage's program (the full path
            // binds whichever copy its lookup matched): counted apart from real failures.
            if (same) {
                for (u32 s = 0; s < Shader::MaxStageTypes; ++s) {
                    if (full->stages[s].present && full->stages[s].pgm_base != selected.stages[s].pgm_base) {
                        ++t.stats.verify_copy;
                        break;
                    }
                }
            }
            // The flattened user data the recorder binds from (its words past what the walker
            // writes keep earlier draws' values on both sides, so this can differ harmlessly).
            if (same) {
                for (u32 s = 0; s < Shader::MaxStageTypes; ++s) {
                    if (full->stages[s].present &&
                        full->stages[s].flattened != selected.stages[s].flattened) {
                        ++t.stats.verify_flat;
                        break;
                    }
                }
            }
            if (!same) {
                static std::atomic<u32> logged{};
                if (++t.stats.verify_failed, logged.fetch_add(1) < 20) {
                    LOG_WARNING(Render_Vulkan,
                                "FEAT-SGT-080: seen select verify: tag {:#x} chose {} but the full "
                                "selection chose {}",
                                tag, fmt::ptr(selected.pipeline),
                                fmt::ptr(full ? full->pipeline : nullptr));
                }
            }
            RecycleSelectedPipeline(std::move(snapshot));
            return full;
        }
        return snapshot;
    }
    miss(reason);
    RecycleSelectedPipeline(std::move(snapshot));

    // Miss: the full selection, then its record.
    auto full = SelectPipelineAhead();
    const auto record = [&]() -> SeenRefuse {
        if (!full || !full->pipeline) return RefuseNoPipeline;
        if (full->is_quad_list) return RefuseQuad;
        if (pipeline_cache.LastKeyUsedLegacy()) return RefuseLegacy;
        // The infos this draw's lookup matched (what its flattened user data came from). A
        // pipeline's own infos are those of the draw that installed it; later draws with the same
        // key can match other infos of the same translations.
        const auto& canonical = full->pipeline->CanonicalStages();
        const auto& infos = pipeline_cache.SelectedInfos();
        SeenRecord rec{};
        SeenParts parts{};
        bool not_canonical = false;
        for (u32 sw = 0; sw < Shader::MaxStageTypes; ++sw) {
            const Shader::Info* info = sw < infos.size() ? infos[sw] : nullptr;
            const Shader::Info* own = sw < canonical.size() ? canonical[sw] : nullptr;
            if (bool(info) != full->stages[sw].present || bool(info) != bool(own)) {
                return RefusePresent;
            }
            if (!info) continue;
            not_canonical |= info != own;
            if (rec.num_stages == SeenStagesMax) return RefuseStages;
#ifdef RYTY_GPU
            if (info->pgm_hash == 0x0c4fac70 && Common::IsGt7()) return RefuseGuarded; // FIX-GT7-295
#endif
            const auto& stage = full->stages[sw];
            const std::span<const u32> ud{stage.user_data.data(), stage.num_user_data};
            if (const u32 key = StageInputs(parts, sw, *info, stage.flattened, ud, fetch_of(*info, ud, true));
                key != KeyOk) {
                return SeenRefuse(RefuseNoLayout + key - KeyNoLayout);
            }
            rec.infos[rec.num_stages] = info;
            rec.hw[rec.num_stages] = u8(info->hw_stage);
            const auto* own_pgm = regs.ProgramForStage(u8(info->hw_stage));
            if (!own_pgm) return RefusePresent;
            rec.pgm[rec.num_stages] = own_pgm->Address<VAddr>();
            rec.sw[rec.num_stages] = u8(sw);
            ++rec.num_stages;
        }
        if (rec.num_stages == 0) return RefuseNoStages;
        if (!full->keepalive[0]) return RefuseKeepalive;
        const u64 inputs = FoldParts(full->pipeline, parts);
        rec.inputs = inputs;
        rec.parts = parts;
        rec.epoch = epoch;
        rec.last_use = __rdtsc();
        rec.pipeline = full->pipeline;
        rec.keepalive = full->keepalive[0];
        // Pinned before it is stored: retention does not drop an info a record reads.
        pipeline_cache.SeenPin(std::span<const Shader::Info* const>{rec.infos.data(), rec.num_stages});
        // The same tag, state and inputs again, else a free way, else the least recently hit.
        u32 way = SeenWays;
        for (u32 w = 0; w < SeenWays && way == SeenWays; ++w) {
            if (bucket.tag[w] == tag && bucket.state[w] == state &&
                t.records[b * SeenWays + w].inputs == inputs) {
                way = w;
            }
        }
        for (u32 w = 0; w < SeenWays && way == SeenWays; ++w) {
            if (bucket.tag[w] == 0) way = w;
        }
        if (way == SeenWays) {
            way = 0;
            for (u32 w = 1; w < SeenWays; ++w) {
                if (t.records[b * SeenWays + w].last_use < t.records[b * SeenWays + way].last_use) {
                    way = w;
                }
            }
        }
        bucket.tag[way] = tag;
        bucket.state[way] = state;
        t.records[b * SeenWays + way] = std::move(rec);
        if (not_canonical) ++t.stats.not_canonical;
        return Refuses;
    };
    if (const SeenRefuse refused = record(); refused == Refuses) {
        ++t.stats.recorded;
    } else {
        ++t.stats.not_recorded;
        ++t.stats.refused[refused];
    }    if (stats_on) t.stats.miss_ticks += __rdtsc() - start;
    return full;
}

} // namespace Vulkan
