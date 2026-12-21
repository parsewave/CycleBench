#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace vp {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

constexpr u32 CYCLE_LIMIT = 262144;
constexpr u32 FNV_INIT = 0x811c9dc5u;
constexpr u32 FNV_PRIME = 0x01000193u;
constexpr u32 MAX_CKPTS = 1024;
constexpr u32 IMEM_SIZE = 1024;

enum Op : u8 {
    OP_ADD = 0, OP_SUB = 1, OP_AND = 2, OP_OR = 3, OP_XOR = 4,
    OP_ADDI = 5, OP_SHLI = 6, OP_SHRI = 7, OP_LUI = 8,
    OP_MUL = 9, OP_LODCALC = 10,
    OP_BEQ = 11, OP_BNE = 12, OP_BLT = 13, OP_JMP = 14,
    OP_QPACK = 15, OP_QADD = 16, OP_QMUL = 17, OP_QMAD = 18, OP_QREDUCE = 19,
    OP_SAMPLE = 20, OP_QSAMPLE = 21, OP_FENCE = 22, OP_HALT = 23
};

struct DecodedInsn {
    u32 raw = 0;
    u32 pc = 0;
    u8 op = OP_HALT;
    u8 rd = 0;
    u8 ra = 0;
    u8 rb = 0;
    i32 simm = 0;
    u32 uimm = 0;
    u8 surf = 0;
    u8 bias = 0;
    u8 mode = 0;
};

inline DecodedInsn decode_word(u32 w, u32 pc) {
    DecodedInsn d;
    d.raw = w;
    d.pc = pc;
    d.op = static_cast<u8>((w >> 26) & 0x3f);
    d.rd = static_cast<u8>((w >> 22) & 0xf);
    d.ra = static_cast<u8>((w >> 18) & 0xf);
    d.rb = static_cast<u8>((w >> 14) & 0xf);
    if (d.op == OP_ADDI) {
        u32 v = (w >> 6) & 0xfff;
        d.simm = (v & 0x800) ? static_cast<i32>(v | 0xfffff000u) : static_cast<i32>(v);
    } else if (d.op == OP_SHLI || d.op == OP_SHRI) {
        d.uimm = (w >> 6) & 0x1f;
    } else if (d.op == OP_LUI) {
        d.uimm = (w >> 6) & 0xffff;
    } else if (d.op == OP_BEQ || d.op == OP_BNE || d.op == OP_BLT) {
        u32 off = (w >> 4) & 0x3ff;
        d.simm = (off & 0x200) ? static_cast<i32>(off | 0xfffffc00u) : static_cast<i32>(off);
    } else if (d.op == OP_JMP) {
        d.uimm = w & 0x3ff;
    } else if (d.op == OP_SAMPLE || d.op == OP_QSAMPLE) {
        d.surf = static_cast<u8>((w >> 16) & 0x3);
        d.bias = static_cast<u8>((w >> 13) & 0x7);
        d.mode = static_cast<u8>((w >> 11) & 0x3);
    }
    return d;
}

inline bool is_alu_op(u8 op) {
    return op <= OP_LUI;
}
inline bool is_branch_op(u8 op) {
    return op == OP_BEQ || op == OP_BNE || op == OP_BLT || op == OP_JMP;
}
inline bool is_vec_op(u8 op) {
    return op == OP_QPACK || op == OP_QADD || op == OP_QMUL || op == OP_QMAD || op == OP_QREDUCE;
}
inline bool is_sample_op(u8 op) {
    return op == OP_SAMPLE || op == OP_QSAMPLE;
}
inline bool writes_scalar(u8 op) {
    return op <= OP_LODCALC || op == OP_QREDUCE || op == OP_SAMPLE;
}
inline bool writes_quad(u8 op) {
    return (op >= OP_QPACK && op <= OP_QMAD) || op == OP_QSAMPLE;
}

inline u32 fnv_step(u32 h, u8 tag, u32 val) {
    const u8 bytes[5] = {
        tag,
        static_cast<u8>(val & 0xff),
        static_cast<u8>((val >> 8) & 0xff),
        static_cast<u8>((val >> 16) & 0xff),
        static_cast<u8>((val >> 24) & 0xff)
    };
    for (u8 b : bytes) {
        h = (h ^ b) * FNV_PRIME;
    }
    return h;
}

struct SurfCfg {
    bool virt = false;
    bool clamp = false;
};

struct ConfigState {
    std::array<SurfCfg, 4> surf{};
    std::array<std::array<u32, 8>, 4> zmask{};
    std::array<u16, 8192> ptmap{};

    void reset() {
        for (auto& s : surf) s = SurfCfg{};
        for (auto& z : zmask) z.fill(0);
        for (u32 vtile = 0; vtile < 8192; ++vtile) {
            u32 ty = (vtile >> 4) & 0xf;
            ptmap[vtile] = static_cast<u16>((vtile ^ ty) & 0x1fff);
        }
    }

    bool is_zmask(u8 s, u8 tx, u8 ty) const {
        return ((zmask[s][ty >> 1] >> (16u * (ty & 1u) + tx)) & 1u) != 0;
    }
};

struct Checkpoint {
    u32 id = 0;
    u32 cyc = 0;
    u32 digest = 0;
};

// Block addressing helpers
inline u32 make_vtile(u8 s, u8 m, u8 ty, u8 tx) {
    return (static_cast<u32>(s) << 11) | (static_cast<u32>(m) << 8) |
           (static_cast<u32>(ty) << 4) | static_cast<u32>(tx);
}
inline u32 make_dir_key(u8 s, u8 m, u8 ty) {
    return (static_cast<u32>(s) << 5) | (static_cast<u32>(m) << 2) |
           ((static_cast<u32>(ty) >> 2) & 0x3u);
}
inline u32 make_phys_blk(u16 phys, u8 by, u8 bx) {
    return (static_cast<u32>(phys) << 4) | ((static_cast<u32>(by) & 3u) << 2) |
           (static_cast<u32>(bx) & 3u);
}
inline u32 l1_set(u32 a) {
    u32 hi = (((a >> 8) & 1u) << 5) | (((a >> 2) & 3u) << 3) |
             (((a >> 4) & 1u) << 2) | (a & 3u);
    u32 lo = (((a >> 12) & 7u) << 3) | (((a >> 15) & 3u) << 1) | ((a >> 9) & 1u);
    return (hi ^ lo) & 0x3fu;
}
inline u32 l1_tag(u32 a) {
    return (((a >> 9) & 0xffu) << 3) | ((a >> 5) & 0x7u);
}
inline u8 sram_bank(u32 addr) {
    return static_cast<u8>((addr ^ (addr >> 4)) & 0x3u);
}

// Generic 2-entry skid buffer (latency >= 1 cycle, capacity 2)
template <typename T>
struct SkidBuf {
    struct Entry {
        T item;
        u32 ready_cyc = 0;
    };
    std::deque<Entry> q;
    static constexpr size_t CAP = 2;

    bool full() const { return q.size() >= CAP; }
    bool empty() const { return q.empty(); }
    bool ready(u32 cyc) const { return !q.empty() && q.front().ready_cyc <= cyc; }
    void push(const T& v, u32 cyc) {
        q.push_back(Entry{v, cyc + 1});
    }
    const T& front() const { return q.front().item; }
    T pop() {
        T v = q.front().item;
        q.pop_front();
        return v;
    }
    void clear() { q.clear(); }
};

struct BlockReq {
    u8 stream = 0;
    u8 slot_id = 0; // completion table slot
    u8 blk_idx = 0; // 0..3 within pass
    u8 surf = 0;
    u8 mip = 0;
    u8 bx = 0;
    u8 by = 0;
    u8 tx = 0;
    u8 ty = 0;
    bool is_zero = false;
    bool is_virt = false;
    bool is_prefetch = false;
    u32 vtile = 0;
    u16 phys_tile = 0;
    u32 phys_addr = 0;
    bool tlb_done = false;
    bool l1_hit = false;
    u32 mem_req_cyc = 0;
    u32 ready_cyc = 0;
};

struct SampleReq {
    u8 stream = 0;
    u8 sample_slot = 0;
    u32 seq = 0;
    u8 rd = 0; // scalar rd or quad qd
    bool is_quad = false;
    u8 surf = 0;
    u8 bias = 0;
    u8 mode = 0; // 0 NEAR, 1 BILIN, 2 TRILIN, 3 ANISO
    u32 uv = 0;
    u32 grad = 0;
    u32 scalar_res = 0;
    std::array<u16, 4> quad_res{};
    // Pass tracking
    u8 pass_idx = 0;
    u8 total_passes = 1;
    u8 comp_slot = 0;
    u32 ready_cyc = 0;
};

struct SampleReply {
    u8 stream = 0;
    u8 sample_slot = 0;
    u8 rd = 0;
    bool is_quad = false;
    u8 lane = 0; // for quad: 0..3
    bool is_last_lane = true;
    u32 val32 = 0;
    u16 val16 = 0;
    u32 rob_seq = 0;
    u32 ready_cyc = 0;
};

struct PassWork {
    SampleReq req;
    std::array<BlockReq, 4> blocks{};
    u8 n_blocks = 0;
    u8 n_nz = 0;
    u8 drain_cursor = 0;
    bool cross_tile = false;
    u8 split_extra = 0;
    u32 ready_cyc = 0;
};

struct CompSlot {
    bool valid = false;
    SampleReq req;
    u8 n_blocks = 0;
    u8 blocks_done = 0;
    u8 recirc_timer = 0;
    bool waiting_recirc = false;
    bool in_accum = false;
    bool in_blend = false;
    u8 accum_lane = 0;
    u32 ready_cyc = 0;
};

struct TlbEntry {
    bool valid = false;
    u16 key = 0;   // 13-bit vtile
    u16 val = 0;   // 13-bit phys
};

struct DirEntry {
    bool valid = false;
    u8 key = 0;    // 7-bit dir key
    u16 val = 0;   // 13-bit base (key << 6)
};

struct WalkSlot {
    bool valid = false;
    bool is_dir_miss = false;
    bool dir_issued = false;
    bool dir_done = false;
    bool page_issued = false;
    u16 vtile = 0;
    u8 dir_key = 0;
    u16 phys_tile = 0;
    u32 ready_cyc = 0;
    std::vector<BlockReq> waiters;
};

struct FhtEntry {
    bool valid = false;
    u8 bx = 0;
    u8 by = 0;
    i32 sx = 0;
    i32 sy = 0;
    u8 conf = 0;
};

struct L1Way {
    bool valid = false;
    u32 tag = 0;
    u8 rrpv = 3;
};

struct MshrEntry {
    bool valid = false;
    u32 phys_addr = 0;
    u8 mip = 0;
    bool is_prefetch = false;
    bool upgraded = false;
    bool gen = false;
    bool sram_sent = false;
    bool sram_done = false;
    u32 fill_ready_cyc = 0;
    struct Waiter {
        bool is_comp = false;
        u8 stream = 0;
        u8 comp_slot = 0;
        u8 blk_idx = 0;
    };
    std::vector<Waiter> waiters;
};

struct SramReq {
    bool is_walk = false;
    bool is_dir = false;
    u32 addr = 0;
    u8 bank = 0;
    u8 id = 0; // mshr id or walk slot id
    bool gen = false;
    u32 ready_cyc = 0;
};

struct SramBankState {
    std::deque<SramReq> fifo; // cap 4
    bool busy = false;
    SramReq active{};
    u32 access_left = 0;
    u32 recovery_left = 0;
    bool data_ready = false; // waiting on split return bus
};

struct RetBusTransfer {
    bool active = false;
    bool is_walk = false;
    u8 beats_left = 0;
    u8 bank = 0;
    SramReq req{};
};

struct RobEntry {
    bool valid = false;
    u32 seq = 0;
    DecodedInsn insn{};
    bool done = false;
    bool is_branch_or_jmp = false;
    bool is_fence_blocker = false; // MUL, LODCALC, VEC, SAMPLE
    u8 tag = 0;
    u32 val = 0;
};

struct StreamSampleSlot {
    bool active = false;
    u32 rob_seq = 0;
    u8 rd = 0;
    bool is_quad = false;
    u32 scalar_res = 0;
    std::array<u16, 4> quad_res{};
    u8 lanes_done_mask = 0;
};

struct ShaderState {
    u8 sid = 0;
    std::array<u32, 16> r{};
    std::array<std::array<u16, 4>, 8> q{};
    u32 grad = (1u << 11);

    std::array<u8, 16> sb{};        // scalar scoreboard (>0 = busy)
    std::array<u8, 8> q_busy{};     // quad whole-reg busy (WAW or QPACK)
    std::array<std::array<bool, 4>, 8> q_lane_ready{};
    bool grad_busy = false;
    u32 next_seq = 1;

    // Fetch & Decode
    u32 pc = 0;
    bool fetch_stall = false;
    bool halted = false;
    bool halt_fetched = false;
    struct Latch {
        bool valid = false;
        DecodedInsn insn{};
        u32 seq = 0;
        u32 va = 0, vb = 0;
        u32 res = 0;
        bool taken = false;
        u32 next_pc = 0;
    };
    Latch fd{}; // F -> D holding register
    Latch dx{}; // D -> X
    Latch xt{}; // X -> T
    Latch tw{}; // T -> W

    // Side execution units
    std::array<Latch, 2> mul_pipe{}; // X(m1) -> M2 -> W(m3)
    std::array<Latch, 2> lod_pipe{}; // G1 -> G2 (writes WB at G2)

    struct VecOpActive {
        bool valid = false;
        Latch op{};
        u32 latency_left = 0;
        bool is_reduce = false;
    };
    struct VecPipe {
        std::vector<VecOpActive> ops;
        u32 issue_busy = 0;
    } vec{};
    u32 reduce_busy = 0; // 7-cycle non-pipelined occupancy for QREDUCE

    struct ReplyWb {
        bool valid = false;
        SampleReply rep{};
        u32 ready_cyc = 0;
    } reply_wb{};

    // Sample slots & issue FIFO
    std::array<StreamSampleSlot, 6> slots{};
    u32 sample_spacing = 0; // 2 cycles
    std::deque<SampleReq> tex_issue_fifo; // cap 2

    // 16-entry ROB
    std::deque<RobEntry> rob;
    bool sb_pressure = false; // registered scoreboard pressure bit

    // Stats & Digest
    u32 ops = 0;
    u32 digest = FNV_INIT;
    u32 last_ckpt_cyc = 0;
};

} // namespace vp

struct DeviceState {
    vp::ConfigState cfg;
    std::array<std::array<vp::u32, vp::IMEM_SIZE>, 2> imem{};

    // Control/Status
    bool busy = false;
    bool done = false;
    bool limit = false;
    bool err = false;
    vp::u32 sel_stream = 0;
    vp::u32 sel_imem_idx = 0;
    vp::u32 sel_cfg_idx = 0;

    std::array<vp::ShaderState, 2> sh{};
    std::vector<vp::Checkpoint> ckpts;
    vp::u32 cycle = 0;

    // 13 Ready/Valid skid buffers
    std::array<vp::SkidBuf<vp::SampleReq>, 2> req_skid;
    std::array<vp::SkidBuf<vp::SampleReply>, 2> reply_skid;
    std::array<vp::SkidBuf<vp::BlockReq>, 2> demand_skid;
    vp::SkidBuf<vp::BlockReq> block_ret_skid;
    vp::SkidBuf<vp::BlockReq> prefetch_skid;
    vp::SkidBuf<vp::SramReq> mem_req_skid;
    vp::SkidBuf<vp::u8> upgrade_skid;
    vp::SkidBuf<vp::u8> fill_ret_skid;
    vp::SkidBuf<vp::SramReq> walk_req_skid;
    vp::SkidBuf<vp::SramReq> walk_ret_skid;

    // Shared sampler & ingress
    vp::u8 ingress_sel = 0;
    vp::u8 burst_cnt = 0;
    vp::u8 recirc_credits = 6;
    std::deque<vp::SampleReq> recirc_fifo; // cap 6
    vp::SkidBuf<vp::PassWork> exp_pipe;
    std::deque<vp::PassWork> split_pipe;
    std::deque<vp::BlockReq> drain_queue; // cap 2
    struct ZmaskBypass {
        vp::u8 slot_id = 0;
        vp::u32 ready_cyc = 0;
    };
    std::deque<ZmaskBypass> zmask_pipe;
    std::array<vp::CompSlot, 12> comp_table{};
    vp::u8 accum_stream_sel = 0;

    // Translation
    std::array<vp::TlbEntry, 16> tlb{};
    vp::u16 tlb_plru = 0; // 15-bit tree PLRU
    std::array<vp::DirEntry, 8> dir_cache{};
    vp::u8 dir_plru = 0;  // 7-bit tree PLRU
    std::array<vp::WalkSlot, 4> walkers{};

    // FHT & Prefetcher
    std::array<vp::FhtEntry, 16> fht{};
    bool has_parent_staging = false;
    vp::BlockReq parent_staging{};
    std::deque<vp::BlockReq> pf_probe_queue; // cap 4
    vp::u32 pf_spacing = 0;

    // Shared Cache & Memory
    std::array<std::deque<vp::BlockReq>, 2> demand_fifo; // cap 4 each
    vp::u8 l1_stream_sel = 0;
    std::array<std::array<vp::L1Way, 4>, 64> l1{};
    vp::u32 l1_port_busy = 0;
    std::array<vp::MshrEntry, 8> mshrs{};
    std::deque<vp::u8> fill_ret_fifo; // cap 4
    bool fill_fanout_active = false;
    vp::u8 fill_fanout_mshr = 0;
    size_t fill_fanout_idx = 0;

    std::array<vp::SramBankState, 4> banks{};
    vp::RetBusTransfer ret_bus{};
    vp::u8 bank_sel_ptr = 0;
    vp::u8 walk_burst_cnt = 0;
    bool last_ret_was_walk = false;
    vp::u8 last_ret_bank = 0;

    void reset_config() { cfg.reset(); }
    void soft_reset();
};
