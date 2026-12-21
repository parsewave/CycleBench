#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace texvp {

constexpr uint32_t CYCLE_LIMIT = 262144;
constexpr uint32_t MAX_CKPTS = 1024;
constexpr uint32_t FNV_INIT = 0x811c9dc5u;
constexpr uint32_t FNV_PRIME = 0x01000193u;

enum Opcode : uint8_t {
    OP_ADD = 0, OP_SUB = 1, OP_AND = 2, OP_OR = 3, OP_XOR = 4,
    OP_ADDI = 5, OP_SHLI = 6, OP_SHRI = 7, OP_LUI = 8,
    OP_MUL = 9, OP_LODCALC = 10,
    OP_BEQ = 11, OP_BNE = 12, OP_BLT = 13, OP_JMP = 14,
    OP_QPACK = 15, OP_QADD = 16, OP_QMUL = 17, OP_QMAD = 18,
    OP_QREDUCE = 19, OP_SAMPLE = 20, OP_QSAMPLE = 21,
    OP_FENCE = 22, OP_HALT = 23
};

struct CkptRecord {
    uint32_t word0 = 0; // (stream << 16) | stream_idx
    uint32_t cyc = 0;
    uint32_t digest = 0;
};

struct SurfaceCfg {
    bool virt = false;
    bool clamp = false;
};

struct GradFields {
    uint8_t taps = 1;
    int8_t dir_u = 0;
    int8_t dir_v = 0;
    uint8_t lod = 0;
    uint8_t lf = 0;
    uint16_t packed = 1u << 11; // taps=1, dir_u=0, dir_v=0, lod=0, lf=0
};

// Generic 2-entry skid buffer (1-cycle minimum latency when empty)
template <typename T>
struct SkidBuf {
    std::array<T, 2> buf{};
    int head = 0;
    int count = 0;
    std::array<uint64_t, 2> ready_cyc{};

    void reset() {
        head = 0;
        count = 0;
    }
    bool can_push() const { return count < 2; }
    void push(const T& item, uint64_t cur_cyc) {
        int idx = (head + count) & 1;
        buf[idx] = item;
        ready_cyc[idx] = cur_cyc + 1;
        ++count;
    }
    bool has_ready(uint64_t cur_cyc) const {
        return count > 0 && ready_cyc[head] <= cur_cyc;
    }
    const T& front() const { return buf[head]; }
    T pop() {
        T item = buf[head];
        head = (head + 1) & 1;
        --count;
        return item;
    }
};

struct SampleReq {
    uint8_t stream = 0;
    uint8_t slot_id = 0;    // 0..5 shader sample slot
    uint8_t rd = 0;         // scalar rd or quad qd
    bool is_quad = false;
    uint32_t uv = 0;
    uint8_t surf = 0;
    uint8_t bias = 0;
    uint8_t mode = 0;       // 0=NEAR,1=BILIN,2=TRILIN,3=ANISO
    GradFields grad{};
    uint32_t scalar_val = 0;
    std::array<uint16_t, 4> quad_val{};
    uint8_t num_passes = 1;
    uint8_t base_mip = 0;
    uint32_t rob_seq = 0;
};

struct PassWork {
    int comp_slot = -1;
    uint8_t pass_idx = 0;
    bool is_recirc = false;
};

struct BlockReq {
    int comp_slot = -1;
    uint8_t block_idx = 0; // 0..3 within pass
    uint8_t stream = 0;
    uint8_t surf = 0;
    uint8_t mip = 0;
    uint8_t bx = 0;
    uint8_t by = 0;
    uint16_t vtile = 0;
    uint32_t phys_addr = 0; // 17-bit physical block address
    bool is_prefetch = false;
    bool is_zero = false;
    uint64_t ready_cyc = 0;
};

struct BlockRet {
    int comp_slot = -1;
    uint8_t block_idx = 0;
};

struct ReplyItem {
    uint8_t stream = 0;
    uint8_t slot_id = 0;
    uint8_t rd = 0;
    bool is_quad = false;
    uint8_t lane = 0;
    bool is_last = true;
    uint32_t val = 0;
    uint32_t rob_seq = 0;
};

struct MemReq {
    uint32_t addr = 0;     // 17-bit block addr or walk addr
    bool is_walk = false;
    bool is_dir = false;
    int id = -1;           // MSHR index (0..7) or Walker slot (0..3)
    uint8_t gen = 0;
    uint8_t stream = 0;
};

struct FillRet {
    int mshr_idx = -1;
    uint8_t gen = 0;
};

struct WalkRet {
    int walker_slot = -1;
    bool is_dir = false;
};

struct RobEntry {
    uint32_t seq = 0;
    uint8_t tag = 0;
    uint32_t val = 0;
    bool done = false;
    uint64_t retire_earliest = 0;
};

struct PipeInst {
    bool valid = false;
    uint32_t pc = 0;
    uint32_t raw = 0;
    uint8_t op = 0;
    uint8_t rd = 0;
    uint8_t ra = 0;
    uint8_t rb = 0;
    int32_t imm = 0;
    uint8_t surf = 0;
    uint8_t bias = 0;
    uint8_t mode = 0;
    uint32_t rob_seq = 0;
    uint32_t val_a = 0;
    uint32_t val_b = 0;
    uint32_t res = 0;
    bool writes_scalar_w = false; // ALU op writing rd != 0 in W
    uint8_t sample_slot = 0;
};

struct MulStage {
    bool valid = false;
    uint8_t rd = 0;
    uint32_t res = 0;
    uint32_t rob_seq = 0;
};

struct ShaderCore {
    uint8_t sid = 0;
    std::array<uint32_t, 1024> imem{};
    std::array<uint32_t, 16> r{};
    std::array<std::array<uint16_t, 4>, 8> q{};
    GradFields grad{};

    // Scoreboards
    uint16_t sb = 0; // bit i = scalar reg i pending from MUL/LOD/QRED/SAMPLE
    std::array<bool, 8> qbusy{};
    std::array<uint8_t, 8> qlane_ready{}; // 4 bits per qreg (0xF when ready)

    // Fetch / Decode / X / T / W
    uint32_t fetch_pc = 0;
    bool fetch_halted = false;
    bool stream_done = false;
    PipeInst d_reg{};
    PipeInst x_reg{};
    PipeInst t_reg{};
    PipeInst w_reg{};

    // 16-entry ROB
    std::deque<RobEntry> rob;
    uint32_t next_rob_seq = 1;

    // 3-stage pipelined scalar multiplier (stage 0=X, 1=T, 2=W/WB)
    std::array<MulStage, 3> mul_pipe{};

    // Non-pipelined gradient unit (2 cycles exec + 15-bit result reg waiting for WB)
    bool grad_busy = false;
    int grad_rem = 0;
    bool grad_wb_pending = false;
    uint8_t grad_rd = 0;
    uint32_t grad_res = 0;
    GradFields grad_next{};
    uint32_t grad_rob_seq = 0;

    // Vector ALU & Reduction Unit
    // Lane stepper: occupied for 4 cycles (cycles D+1..D+4)
    int vec_issue_rem = 0;
    // Stage 1: lane issue/exec (QADD completes here; QMUL/QMAD pass to vec_wb_stage)
    struct VecOp {
        bool valid = false;
        uint8_t op = 0;
        uint8_t qd = 0;
        uint8_t qa = 0;
        uint8_t qb = 0;
        uint8_t lane = 0; // next lane to read/issue (0..3)
        std::array<uint16_t, 4> old_qd{};
        uint32_t rob_seq = 0;
    };
    struct VecPipeStage {
        bool valid = false;
        uint8_t op = 0;
        uint8_t qd = 0;
        uint8_t lane = 0;
        uint16_t val = 0;
        bool is_last = false;
        uint32_t rob_seq = 0;
    };
    VecOp vec_op{};
    VecPipeStage vec_s1{};
    VecPipeStage vec_s2{};

    // Reduction unit (1 slot, steps lanes 0..3 on D+1..D+4, finishes at D+6, waits for scalar WB)
    bool red_busy = false;
    uint8_t red_lane = 0; // 0..3 reading lanes, 4 = finalizing
    int red_rem = 0;
    bool red_wb_pending = false;
    uint8_t red_rd = 0;
    uint8_t red_qa = 0;
    std::array<uint16_t, 4> red_vals{};
    uint32_t red_res = 0;
    uint32_t red_rob_seq = 0;

    // Sample slots (6) + issue spacing counter + 2-entry texture issue FIFO
    struct SampleSlot {
        bool valid = false;
        bool is_quad = false;
        uint8_t rd = 0;
        uint8_t lanes_done = 0;
        uint32_t rob_seq = 0;
    };
    std::array<SampleSlot, 6> slots{};
    int issue_spacing = 0;
    std::deque<SampleReq> tex_fifo; // max 2 entries

    // Scalar sample reply holding slot (1-cycle register before 5-way scalar WB)
    bool samp_wb_pending = false;
    ReplyItem samp_wb_item{};

    // Registered scoreboard pressure bit
    bool pressure_bit = false;
    int pressure_hold = 0;

    // Retirement stats
    uint32_t ops = 0;
    uint32_t digest = FNV_INIT;
    uint32_t ckpt_idx = 0;
    uint32_t last_ckpt_cyc = 0;

    void reset_runtime();
    void mark_rob_done(uint32_t seq, uint64_t cur_cyc);
    int alloc_sample_slot() const;
    int active_sample_count() const;
    bool any_mul_active() const;
    bool fence_blocked() const;
};

struct DeviceSim {
    // Configuration (retained across soft reset)
    std::array<SurfaceCfg, 4> surf{};
    std::array<std::array<uint32_t, 8>, 4> zmask{};
    std::array<bool, 8192> ptmap_custom{};
    std::array<uint16_t, 8192> ptmap_phys{};

    // Shaders
    std::array<ShaderCore, 2> sh{};

    // 13 ready/valid links with 2-entry skid buffers
    std::array<SkidBuf<SampleReq>, 2> req_skid{};
    std::array<SkidBuf<ReplyItem>, 2> rep_skid{};
    std::array<SkidBuf<BlockReq>, 2> dem_skid{};
    SkidBuf<BlockRet> blk_ret_skid{};
    SkidBuf<BlockReq> pref_skid{};
    SkidBuf<MemReq> mem_req_skid{};
    SkidBuf<int> upg_skid{};
    SkidBuf<FillRet> fill_ret_skid{};
    SkidBuf<MemReq> walk_req_skid{};
    SkidBuf<WalkRet> walk_ret_skid{};

    // Shared sampler front-end
    int mp_credits = 6;
    std::deque<PassWork> recirc_fifo; // max 6 entries
    int recirc_burst = 0;             // 3-bit burst counter
    uint8_t ingress_sel = 0;

    struct CompSlot {
        bool valid = false;
        SampleReq req{};
        uint8_t cur_pass = 0;
        uint8_t blocks_expected = 0;
        uint8_t blocks_received = 0;
        uint8_t blocks_ready_mask = 0;
        uint8_t blocks_ready_latched = 0;
        std::array<uint8_t, 4> lane_block_mask{};
        bool pass_expanded = false;
        int recirc_timer = 0;
        bool ready_for_blend = false;
        int accum_rem = 0;
        int next_lane = 0;
    };
    std::array<CompSlot, 12> comp_table{};

    // Expander / 2D Splitter pipeline
    struct ExpanderJob {
        bool valid = false;
        int comp_slot = -1;
        uint8_t pass_idx = 0;
        int rem_cyc = 0;
        std::array<BlockReq, 4> blocks{};
        uint8_t num_blocks = 0;
        uint8_t next_emit = 0;
    };
    std::deque<ExpanderJob> exp_pipe; // pipelined pass expander
    std::deque<BlockReq> drain_queue; // 2-entry drain queue (plus zero-bypass)

    // Accumulator / Blend pipeline (lane-by-lane with stream selection bit!)
    uint8_t blend_stream_sel = 0;
    // 3-stage blend output pipeline before rep_skid
    struct BlendPipeStage {
        bool valid = false;
        ReplyItem item{};
    };
    std::array<BlendPipeStage, 3> blend_pipe{}; // 3-cycle pipeline

    // Shared TLB (16 fully-associative, 15-bit tree PLRU)
    struct TlbEntry {
        bool valid = false;
        uint16_t vtile = 0;
        uint16_t phys = 0;
    };
    std::array<TlbEntry, 16> tlb{};
    uint16_t tlb_plru = 0; // 15 bits (nodes 0..14)

    // Directory cache (8 fully-associative, 7-bit tree PLRU)
    struct DirEntry {
        bool valid = false;
        uint8_t key = 0;
        uint16_t val = 0;
    };
    std::array<DirEntry, 8> dir_cache{};
    uint8_t dir_plru = 0; // 7 bits (nodes 0..6)

    // 4-slot nonblocking Page Table Walker
    struct WalkerSlot {
        bool valid = false;
        BlockReq blk{};
        uint8_t dir_key = 0;
        uint8_t state = 0; // 0=dir_check, 1=wait_dir_req, 2=wait_dir_ret, 3=wait_pt_req, 4=wait_pt_ret, 5=write_tlb
        int delay = 0;
    };
    std::array<WalkerSlot, 4> walker{};
    // Translation stage (1-cycle TLB lookup buffer)
    struct TlbStage {
        bool valid = false;
        BlockReq blk{};
    };
    TlbStage tlb_stage{};

    // Prefetcher: 16-entry FHT, 1 parent staging slot, 4-entry probe queue, spacing counter
    struct FhtEntry {
        bool valid = false;
        int16_t last_x = 0;
        int16_t last_y = 0;
        int16_t stride_x = 0;
        int16_t stride_y = 0;
        uint8_t conf = 0;
    };
    std::array<FhtEntry, 16> fht{};
    bool parent_stage_valid = false;
    BlockReq parent_stage{};
    std::deque<BlockReq> pref_probe_q; // max 4 entries
    int pref_spacing = 0;

    // Shared L1 Cache (64 sets x 4 ways, 2-bit RRIP) & 8 MSHRs
    std::array<std::deque<BlockReq>, 2> dem_fifo{}; // 2x 4-entry demand block FIFOs
    uint8_t l1_stream_sel = 0;
    int l1_port_busy = 0; // 2-cycle L1 tag/data port occupancy!
    struct CacheWay {
        bool valid = false;
        uint16_t tag = 0;
        uint8_t rrpv = 3;
    };
    std::array<std::array<CacheWay, 4>, 64> l1{};

    struct MshrEntry {
        bool valid = false;
        uint32_t addr = 0;
        uint8_t mip = 0;
        bool is_prefetch = false;
        uint8_t gen = 0;
        bool mem_sent = false;
        bool fill_ready = false;
        uint8_t num_reqs = 0;
        std::array<BlockRet, 4> reqs{};
    };
    std::array<MshrEntry, 8> mshrs{};
    std::deque<FillRet> fill_ret_fifo; // 4-entry fill return FIFO
    int fill_fanout_mshr = -1;
    int fill_fanout_idx = 0;

    // 4 SRAM Banks + 8 memory-side records + 64-bit Split Return Bus
    struct BankState {
        std::deque<MemReq> fifo; // max 4 entries
        bool active = false;
        MemReq cur{};
        int access_rem = 0;
        bool ready_for_bus = false;
        int recovery_rem = 0;
    };
    std::array<BankState, 4> banks{};
    struct MemRec {
        bool active = false;
        bool completed = false;
        bool upgraded = false;
        uint8_t gen = 0;
    };
    std::array<MemRec, 8> mem_recs{};

    struct ReturnBus {
        bool busy = false;
        int beats_rem = 0;
        int cur_bank = -1;
        MemReq cur_req{};
        int last_bank = -1;
        bool last_was_walk = false;
        int turnaround_rem = 0;
        uint8_t bank_ptr = 0;    // 2-bit round-robin bank selection pointer
        uint8_t walk_burst = 0;  // 2-bit walk burst counter
    };
    ReturnBus ret_bus{};

    // Device status & checkpoints
    uint64_t cur_cyc = 0;
    bool busy = false;
    bool done = false;
    bool limit_hit = false;
    bool err = false;
    uint32_t ckpt_count = 0;
    std::array<CkptRecord, MAX_CKPTS> ckpts{};

    DeviceSim();
    void reset_config();
    void reset_runtime();
    void run_to_completion();

    // Functional helpers
    static uint32_t fnv1a_retire(uint32_t h, uint8_t tag, uint32_t val);
    static GradFields calc_lod(uint32_t ra, uint32_t rb);
    int bound_coord(uint8_t s, uint8_t m, int c) const;
    bool is_zero_tile(uint8_t s, int tx, int ty) const;
    uint16_t translate_tile(uint8_t s, uint8_t m, int tx, int ty) const;
    uint8_t read_texel(uint8_t s, uint8_t m, int x, int y) const;
    uint32_t sample_bilin(uint8_t s, uint8_t h, int x, int y, int fu, int fv) const;
    void eval_sample(SampleReq& req) const;
    static uint32_t l1_set(uint32_t a);
    static uint16_t l1_tag(uint32_t a);
    static uint8_t sram_bank(uint32_t a);

    // TLB / Dir PLRU helpers
    int tlb_lookup(uint16_t vtile, bool update_plru);
    void tlb_insert(uint16_t vtile, uint16_t phys);
    int dir_lookup(uint8_t key, bool update_plru);
    void dir_insert(uint8_t key, uint16_t val);
    void l1_insert(uint32_t addr, uint8_t mip, bool is_prefetch);

    // Cycle step sub-functions
    void step_cycle();
    void expand_pass(int comp_slot, uint8_t pass_idx);
    void observe_fht(uint8_t stream, uint8_t s, uint8_t m, uint8_t bx, uint8_t by);
};

} // namespace texvp
