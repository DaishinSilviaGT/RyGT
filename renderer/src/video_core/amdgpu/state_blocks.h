// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <bit>
#include <span>
#include <immintrin.h>
#include <xxhash.h>

#include "common/types.h"
#include "video_core/amdgpu/read_ahead_states.h"

namespace AmdGpu {

/// PERF-SGT-484, 485: the parts of the seen draws' check (FEAT-SGT-080) that leave alone what did not change.
/// SHADGT_SEEN_PLAN turns them on, SHADGT_SEEN_PLAN_PARTS says which.
enum SeenLean : u32 {
    LeanTables = 1, ///< a stage's words and descriptors by its plan (seen_plan.h)
    LeanBlocks = 2, ///< the registers' number by the blocks written (StateBlocks)
    LeanMarks = 4,  ///< a register packet with the values that are there marks nothing
    LeanAll = 7,
};

/// What the command thread knows of its registers since the last seen draw's selection, which clears it.
struct SeenRegs {
    bool written{true};  ///< a pipeline register was written
    u64 blocks{~u64{0}}; ///< in which of StateBlocks' blocks
    u32 lean{};          ///< the SeenLean parts in use for the draws of this frame
};

/// PERF-SGT-485: the registers a pipeline is chosen by, as one number: the same registers as
/// ReadAheadStates::PipelineStateHash (a number of its own, the two are never compared). That one copies and
/// hashes all 7 KB of them whenever one was written, at nearly every draw of GT7 and mostly with the values
/// they had. Here each block of 32 registers has its own hash and the number is their sum: only the
/// blocks written since the last draw are read again.
class StateBlocks {
public:
    static constexpr u32 BlockDwords = 32;
    using Ranges = ReadAheadStates;
    static constexpr std::array<u32, 3> First{Ranges::ShGfxFirst / BlockDwords, Ranges::ContextFirst / BlockDwords,
                                              Ranges::PrimitiveFirst / BlockDwords};
    static constexpr std::array<u32, 3> Count{Ranges::ShGfxCount / BlockDwords, Ranges::ContextCount / BlockDwords,
                                              Ranges::PrimitiveCount / BlockDwords};
    static constexpr u32 Blocks = Count[0] + Count[1] + Count[2];
    static_assert(Blocks <= 64);
    static constexpr u64 All = ~u64{0} >> (64 - Blocks);

    /// The blocks among the written ones of a RegsDelta (`word`: its marks, 64 blocks of 32 registers each).
    template <typename Word>
    static u64 Written(Word&& word) {
        u64 bits = 0;
        u32 at = 0;
        for (u32 r = 0; r < First.size(); ++r) {
            const u64 mask = ~u64{0} >> (64 - Count[r]);
            bits |= (word(First[r] / 64) >> (First[r] % 64) & mask) << at;
            at += Count[r];
        }
        return bits;
    }
    static_assert(First[0] % 64 + Count[0] <= 64 && First[1] % 64 + Count[1] <= 64 && First[2] % 64 + Count[2] <= 64);

    /// The number for `regs`, of which the blocks in `written` may have changed since the last call.
    u64 Update(std::span<const u32> regs, u64 written) {
        if (fresh) {
            fresh = false;
            written = All;
        }
        for (written &= All; written != 0; written &= written - 1) {
            const u32 block = std::countr_zero(written);
            const u64 now = HashBlock(regs.data() + size_t(Place[block]) * BlockDwords, Counted[block], block);
            sum += now - hashes[block];
            hashes[block] = now;
        }
        return sum;
    }
    /// Reads every block again at the next Update.
    void Forget() {
        fresh = true;
    }

private:
    static constexpr std::array<u32, Blocks> Place = [] {
        std::array<u32, Blocks> place{};
        u32 at = 0;
        for (u32 r = 0; r < First.size(); ++r) {
            for (u32 i = 0; i < Count[r]; ++i) place[at++] = First[r] + i;
        }
        return place;
    }();
    /// Which registers of a block count: PipelineStateHash leaves out the user data, what the draw packets
    /// write and the dynamic state.
    static constexpr std::array<u32, Blocks> Counted = [] {
        std::array<u32, Blocks> counted{};
        for (u32 block = 0; block < Blocks; ++block) {
            for (u32 i = 0; i < BlockDwords; ++i) {
                const u32 reg = Place[block] * BlockDwords + i;
                if (!Ranges::IsUserData(reg) && !Ranges::IsPerDraw(reg) && !Ranges::IsDynamic(reg)) {
                    counted[block] |= 1u << i;
                }
            }
        }
        return counted;
    }();

    static u64 HashBlock(const u32* regs, u32 counted, u32 block) {
        if (counted == 0) return 0;
        alignas(32) std::array<u32, BlockDwords> words;
        const __m256i bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        for (u32 i = 0; i < BlockDwords; i += 8) {
            const __m256i chosen = _mm256_and_si256(_mm256_set1_epi32(static_cast<int>(counted >> i)), bits);
            const __m256i mask = _mm256_cmpeq_epi32(chosen, bits);
            _mm256_store_si256(reinterpret_cast<__m256i*>(words.data() + i),
                               _mm256_and_si256(mask, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(regs + i))));
        }
        return XXH3_64bits_withSeed(words.data(), sizeof(words), block + 1);
    }

    bool fresh{true};
    u64 sum{};
    std::array<u64, Blocks> hashes{};
};

} // namespace AmdGpu
