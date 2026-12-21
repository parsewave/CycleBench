#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace dvp {

using u8  = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

constexpr u32 kCycleLimit = 262144;
constexpr u32 kMaxCkpts   = 1024;
constexpr u32 kFnvInit    = 0x811c9dc5u;
constexpr u32 kFnvPrime   = 0x01000193u;

enum Opcode : u8 {
    OP_ADD = 0, OP_SUB, OP_AND, OP_OR, OP_XOR,
    OP_ADDI, OP_SHLI, OP_SHRI, OP_LUI, OP_MUL, OP_LODCALC,
    OP_BEQ, OP_BNE, OP_BLT, OP_JMP,
    OP_QPACK, OP_QADD, OP_QMUL, OP_QMAD, OP_QREDUCE,
    OP_SAMPLE, OP_QSAMPLE, OP_FENCE, OP_HALT
};

struct DecodedInstr {
    u32 raw = 0;
    u16 pc = 0;
    u8 op = OP_HALT;
    u8 rd = 0;
    u8 ra = 0;
    u8 rb = 0;
    i32 imm = 0;      // ADDI signed, LUI/SHLI/SHRI/JMP/branch offset
    u8 surf = 0;
    u8 bias = 0;
    u8 mode = 0;      // 0=NEAR, 1=BILIN, 2=TRILIN, 3=ANISO
    bool valid = false;
};

template <typename T>
struct SkidBuf {
    T buf[2]{};
    int head = 0;
    int cnt = 0;
    bool next_push = false;
    T next_item{};
    bool next_pop = false;

    void reset() {
        head = 0;
        cnt = 0;
        next_push = false;
        next_pop = false;
    }

    bool can_push() const { return cnt < 2; }
    bool valid() const { return cnt > 0; }
    const T& front() const { return buf[head]; }

    void push(const T& v) {
        next_push = true;
        next_item = v;
    }

    void pop() {
        next_pop = true;
    }

    void commit() {
        if (next_pop && cnt > 0) {
            head ^= 1;
            --cnt;
        }
        if (next_push && cnt < 2) {
            buf[(head + cnt) & 1] = next_item;
            ++cnt;
        }
        next_push = false;
        next_pop = false;
    }
};

struct ShaderReq {
    u8 stream = 0;
    u8 tag = 0;      // sample slot 0..5
    bool is_quad = false;
    u8 surf = 0;
    u8 mode = 0;     // 0=NEAR,1=BILIN,2=TRILIN,3=ANISO
    u8 mip = 0;      // base mip m
    u8 lf = 0;
    u8 taps = 1;
    i32 dir_u = 0;
    i32 dir_v = 0;
    u16 u = 0;       // Q8.4
    u16 v = 0;       // Q8.4
    u32 raw_result = 0; // functional result for scalar, or packed
    std::array<u16, 4> q_result{};
};

struct ShaderReply {
    u8 tag = 0;
    bool is_quad = false;
    u8 lane = 0;
    bool last_lane = true;
    u32 scalar_val = 0;
    u16 lane_val = 0;
};

struct DemandBlockReq {
    u8 stream = 0;
    u8 slot_id = 0;     // completion table slot 0..11
    u8 blk_idx = 0;     // 0..3 within pass
    u8 surf = 0;
    u8 mip = 0;
    u8 bx = 0;          // bounded 0..63
    u8 by = 0;          // bounded 0..63
    bool is_virt = false;
    u16 vtile = 0;      // 13-bit virtual tile
    u32 phys_block = 0; // 17-bit physical block (if direct or translated)
    bool tlb_done = false;
    bool is_prefetch = false;
    u32 ready_cycle = 0;
};

struct BlockReturn {
    u8 stream = 0;
    u8 slot_id = 0;
    u8 blk_idx = 0;
};

struct PrefetchReq {
    u8 surf = 0;
    u8 mip = 0;
    u32 phys_block = 0; // 17-bit
};

struct MemReq {
    u32 addr = 0;       // 17-bit physical block addr (tex) or walk addr (0x18000|key / 0x10000|vtile)
    bool is_walk = false;
    bool is_dir = false;
    u8 walk_slot = 0;
    u8 mshr_id = 0;
    u8 gen = 0;
    bool is_prefetch = false;
    u8 bank = 0;
};

struct UpgradeMsg {
    u8 mshr_id = 0;
    u8 gen = 0;
};

struct FillReturn {
    u8 mshr_id = 0;
    u8 gen = 0;
    bool is_prefetch = false;
};

struct WalkReq {
    u8 walk_slot = 0;
    u32 addr = 0;
    bool is_dir = false;
};

struct WalkReturn {
    u8 walk_slot = 0;
    bool is_dir = false;
};

struct CkptRecord {
    u32 id = 0;
    u32 cyc = 0;
    u32 digest = 0;
};

struct RobEntry {
    bool valid = false;
    u8 op = 0;
    u8 rd = 0;
    bool is_quad = false;
    bool writes_scalar = false;
    bool writes_quad = false;
    bool ready = false;
    u8 ready_cycle = 0; // not used as countdown, use actual cycle
    u32 retire_at = 0;  // earliest cycle it can retire
    u8 tag = 0;
    u32 val = 0;
    bool is_sample = false;
    u8 sample_slot = 0;
    u8 lanes_done = 0;  // bitmask for QSAMPLE
};

struct SampleSlot {
    bool busy = false;
    bool completed = false;
    u32 rob_seq = 0;
    bool is_quad = false;
    u8 rd = 0;
    u8 lanes_mask = 0;
    u32 scalar_val = 0;
    std::array<u16, 4> q_val{};
};

struct CompletionSlot {
    bool active = false;
    u8 stream = 0;
    u8 shader_tag = 0;
    bool is_quad = false;
    u8 surf = 0;
    u8 mode = 0;
    u8 mip = 0;
    u8 lf = 0;
    u8 taps = 1;
    i32 dir_u = 0;
    i32 dir_v = 0;
    u16 u = 0;
    u16 v = 0;
    u8 cur_pass = 0;
    u8 total_passes = 1;
    u8 expected_blocks = 0;
    u8 ready_mask = 0;
    u8 accum_mask = 0;
    bool all_zmasked = true;
    u32 recirc_timer = 0;
    bool recirc_pending = false;
    u32 accum_done_cycle = 0;
    u8 nonzero_blocks = 0;
    bool pass_expanded = false;
    bool blocks_dispatched = false;
    u8 reply_lane = 0;
    u32 raw_result = 0;
    std::array<u16, 4> q_result{};
};

struct MshrEntry {
    bool valid = false;
    u32 phys_block = 0;
    u8 mip = 0;
    bool is_prefetch = false;
    u8 gen = 0;
    bool upgraded = false;
    bool filled = false;
    struct Waiter {
        u8 stream = 0;
        u8 slot_id = 0;
        u8 blk_idx = 0;
    };
    Waiter waiters[4]{};
    u8 waiter_count = 0;
};

struct WalkSlot {
    bool active = false;
    u8 stage = 0; // 0=need_dir, 1=wait_dir, 2=need_pt, 3=wait_pt
    u16 vtile = 0;
    u8 dir_key = 0;
    u16 phys_tile = 0;
    u32 ready_cycle = 0;
    DemandBlockReq req{};
    bool has_merged[4]{};
    DemandBlockReq merged[4]{};
    u8 merged_cnt = 0;
};

struct FhtEntry {
    bool valid = false;
    i32 bx = 0;
    i32 by = 0;
    i32 dx = 0;
    i32 dy = 0;
    u8 conf = 0;
};

struct L1Way {
    bool valid = false;
    u16 tag = 0;
    u8 rrpv = 3;
};

struct TlbEntry {
    bool valid = false;
    u16 key = 0;   // 13-bit vtile
    u16 val = 0;   // 13-bit physical
};

struct DirEntry {
    bool valid = false;
    u8 key = 0;    // 7-bit dir key
    u16 val = 0;   // 13-bit
};

struct MemRecord {
    bool active = false;
    bool completed = false;
    bool upgraded = false;
    bool is_prefetch = false;
    u8 gen = 0;
    u8 bank = 0;
};

struct BankState {
    std::deque<MemReq> fifo;
    bool busy = false;
    MemReq active{};
    u32 access_done_cycle = 0;
    u32 recover_done_cycle = 0;
    bool data_ready = false;
};

} // namespace dvp
