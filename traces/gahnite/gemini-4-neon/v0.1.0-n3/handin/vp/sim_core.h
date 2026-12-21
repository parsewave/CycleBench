#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;
using i16 = std::int16_t;

static constexpr u32 kCycleLimit = 262144;
static constexpr u32 kMaxCkpts = 1024;
static constexpr u32 kFnvInit = 0x811c9dc5u;
static constexpr u32 kFnvPrime = 0x01000193u;

enum class Op : u8 {
    ADD = 0, SUB = 1, AND = 2, OR = 3, XOR = 4,
    ADDI = 5, SHLI = 6, SHRI = 7, LUI = 8,
    MUL = 9, LODCALC = 10,
    BEQ = 11, BNE = 12, BLT = 13, JMP = 14,
    QPACK = 15, QADD = 16, QMUL = 17, QMAD = 18, QREDUCE = 19,
    SAMPLE = 20, QSAMPLE = 21, FENCE = 22, HALT = 23
};

struct DecodedInsn {
    Op op = Op::ADD;
    u32 raw = 0;
    u16 pc = 0;
    u8 rd = 0;
    u8 ra = 0;
    u8 rb = 0;
    u8 qd = 0;
    u8 qa = 0;
    u8 qb = 0;
    i32 imm = 0;
    u16 target = 0;
    u8 surf = 0;
    u8 bias = 0;
    u8 mode = 0; // 0=NEAR, 1=BILIN, 2=TRILIN, 3=ANISO
    bool uses_ra = false;
    bool uses_rb = false;
    bool writes_r = false;
    bool uses_qa = false;
    bool uses_qb = false;
    bool uses_qd = false;
    bool writes_q = false;
};

struct GradState {
    u8 taps = 1;   // 1..8
    i32 dir_u = 0; // -1, 0, +1
    i32 dir_v = 0; // -1, 0, +1
    u8 lod = 0;    // 0..7
    u8 lf = 0;     // 0..15

    u32 pack15() const {
        u32 du = static_cast<u32>(dir_u) & 3u;
        u32 dv = static_cast<u32>(dir_v) & 3u;
        return ((static_cast<u32>(taps) & 15u) << 11) |
               (du << 9) | (dv << 7) |
               ((static_cast<u32>(lod) & 7u) << 4) |
               (static_cast<u32>(lf) & 15u);
    }
};

// Standard 2-entry RTL skid buffer (registered valid and ready, 1-cycle pass-through)
template <typename T>
struct SkidBuf {
    bool out_valid = false;
    T out_data{};
    bool skid_valid = false;
    T skid_data{};

    // Snapshot for cycle-stepped updates
    bool pending_pop = false;
    bool pending_push = false;
    T pending_in{};

    void clear() {
        out_valid = false;
        skid_valid = false;
        pending_pop = false;
        pending_push = false;
    }

    bool can_push() const { return !skid_valid; }
    bool valid() const { return out_valid; }
    const T& front() const { return out_data; }

    void pop() { pending_pop = true; }
    void push(const T& v) { pending_push = true; pending_in = v; }

    void step() {
        if (pending_pop) {
            if (skid_valid) {
                out_data = skid_data;
                out_valid = true;
                skid_valid = false;
                if (pending_push) {
                    skid_data = pending_in;
                    skid_valid = true;
                }
            } else if (pending_push) {
                out_data = pending_in;
                out_valid = true;
            } else {
                out_valid = false;
            }
        } else if (pending_push) {
            if (!out_valid) {
                out_data = pending_in;
                out_valid = true;
            } else {
                skid_data = pending_in;
                skid_valid = true;
            }
        }
        pending_pop = false;
        pending_push = false;
    }
};

struct Checkpoint {
    u32 word0 = 0; // (stream << 16) | stream_idx
    u32 cyc = 0;
    u32 digest = 0;
};

struct SampleReq {
    u8 stream = 0;
    u8 tag = 0;      // 0..5
    bool is_quad = false;
    u8 dest = 0;     // rd or qd
    u32 uv = 0;
    u8 surf = 0;
    u8 bias = 0;
    u8 mode = 0;
    GradState grad{};
    u8 pass_idx = 0;
    u8 total_passes = 1;
    bool is_recirc = false;
    u8 comp_slot = 0; // 0..11
};

struct SampleReply {
    u8 stream = 0;
    u8 tag = 0;
    bool is_quad = false;
    u8 dest = 0;
    u8 lane = 0; // 0..3 for quad
    bool last_lane = true;
    u32 data = 0; // 32-bit for scalar, 16-bit in low half for quad
};

struct BlockReq {
    u8 stream = 0;
    u8 comp_slot = 0;
    u8 block_idx = 0; // 0..3 within pass
    u8 surf = 0;
    u8 mip = 0;
    u8 bx = 0; // 0..63
    u8 by = 0; // 0..63
    u32 phys_addr = 0; // 17-bit physical block addr
    bool is_zero = false;
};

struct BlockRet {
    u8 stream = 0;
    u8 comp_slot = 0;
    u8 block_idx = 0;
    bool is_zero = false;
    u32 phys_addr = 0;
};

struct PrefetchReq {
    u8 surf = 0;
    u8 mip = 0;
    u32 phys_addr = 0;
};

struct MemReq {
    u8 mshr_id = 0;
    u8 gen = 0;
    u32 phys_addr = 0;
    bool is_prefetch = false;
};

struct UpgradeReq {
    u8 mshr_id = 0;
    u8 gen = 0;
};

struct FillRet {
    u8 mshr_id = 0;
    u8 gen = 0;
    u32 phys_addr = 0;
};

struct WalkReq {
    u8 walker_slot = 0;
    bool is_dir = false;
    u32 walk_addr = 0; // 0x18000|key or 0x10000|vtile
    u16 key_or_vtile = 0;
};

struct WalkRet {
    u8 walker_slot = 0;
    bool is_dir = false;
    u16 key_or_vtile = 0;
    u16 value = 0;
};

struct RobEntry {
    u32 id = 0;
    Op op = Op::ADD;
    bool done = false;
    bool done_now = false;
    u8 tag = 0;
    u32 val = 0;
};

struct PipeInsn {
    DecodedInsn dec{};
    u32 rob_id = 0;
    u32 res = 0;
    bool taken = false;
    u16 next_pc = 0;
    u8 sample_tag = 0;
    u32 qval = 0;
};

struct SampleSlot {
    bool valid = false;
    bool is_quad = false;
    u8 dest = 0;
    u32 rob_id = 0;
    u8 lanes_done = 0;
    u16 qdata[4] = {0, 0, 0, 0};
};

struct VecIssueState {
    bool valid = false;
    PipeInsn insn{};
    u8 lane = 0;
    u16 red_lanes[4] = {0, 0, 0, 0};
};

struct VecPipeLane {
    bool valid = false;
    PipeInsn insn{};
    u8 lane = 0;
    u16 val = 0;
};

struct ShaderState {
    u8 sid = 0;
    std::array<u32, 1024> imem{};
    u16 pc = 0;
    bool fetch_halted = false;
    bool halted = false;

    std::array<u32, 16> rf{};
    std::array<bool, 16> sb{};
    std::array<bool, 16> sb_is_sample{};
    std::array<std::array<u16, 4>, 8> qf{};
    std::array<bool, 8> qbusy{};
    std::array<bool, 8> qbusy_is_sample{};
    std::array<std::array<bool, 4>, 8> qlane{};
    GradState grad{};

    std::optional<DecodedInsn> d_insn;
    std::optional<PipeInsn> e_insn;
    std::optional<PipeInsn> t_insn;
    std::optional<PipeInsn> m2_insn;
    std::optional<PipeInsn> grad_hold;
    std::optional<PipeInsn> red_slot;
    std::optional<PipeInsn> w_insn;

    VecIssueState vec_issue{};
    VecPipeLane vec_v1{};
    VecPipeLane vec_wb{};

    std::deque<RobEntry> rob;
    u32 next_rob_id = 0;

    std::array<SampleSlot, 6> sample_slots{};
    u8 issue_spacing = 0;
    std::deque<SampleReq> tex_issue_fifo; // 2 entries
    std::optional<PipeInsn> pending_scalar_sample;

    bool pressure_reg = false; // registered scoreboard pressure bit

    u32 ops = 0;
    u32 digest = kFnvInit;
    u32 ckpt_idx = 0;
    u32 last_ckpt_cyc = 0;

    void reset_runtime();
};

// Shared front-end pass pipeline structs
struct PassBlockInfo {
    u8 surf = 0;
    u8 mip = 0;
    u8 bx = 0;
    u8 by = 0;
    u8 tx = 0;
    u8 ty = 0;
    u16 vtile = 0;
    bool is_zero = false;
};

struct ExpanderPass {
    SampleReq req{};
    u8 mip = 0;
    u8 num_blocks = 0;
    PassBlockInfo blocks[4]{};
    u8 lane_block_mask[4] = {0, 0, 0, 0}; // which of blocks[0..num_blocks-1] lane k needs
    u8 split_delay = 0; // remaining cycles in 2D splitter
    u8 emit_idx = 0;
};

struct CompSlot {
    bool valid = false;
    SampleReq req{};
    u8 num_blocks = 0;
    u8 blocks_ready_mask = 0;
    u8 lane_block_mask[4] = {0, 0, 0, 0};
    u8 next_lane = 0;        // 0..3 for final output
    u8 accum_remaining = 0;  // iterative accumulator cycles remaining before recirc/blend
    u8 recirc_timer = 0;     // recirculation timer
    bool awaiting_recirc = false;
    bool ready_for_blend = false;
    // Functional precomputed results for lanes 0..3 and scalar
    u32 scalar_result = 0;
    u16 quad_result[4] = {0, 0, 0, 0};
};

struct BlendStage {
    bool valid = false;
    SampleReply rep{};
};

struct ZeroBypassStage {
    bool valid = false;
    BlockRet ret{};
};

struct XlatItem {
    BlockReq breq{};
    u16 vtile = 0;
    u8 dir_key = 0;
    bool is_virt = false;
};

struct TlbEntry {
    bool valid = false;
    u16 vtile = 0; // 13-bit
    u16 phys = 0;  // 13-bit
};

struct DirEntry {
    bool valid = false;
    u8 key = 0;    // 7-bit
    u16 val = 0;   // 13-bit
};

struct WalkerSlot {
    bool valid = false;
    XlatItem item{};
    u8 state = 0; // 0=idle, 1=dir_lookup_delay, 2=wait_dir_req, 3=wait_dir_ret, 4=wait_page_req, 5=wait_page_ret, 6=install_tlb
    u8 delay = 0;
};

struct FhtEntry {
    bool valid = false;
    i32 last_bx = 0;
    i32 last_by = 0;
    i32 stride_x = 0;
    i32 stride_y = 0;
    u8 conf = 0; // 0..3
};

struct PrefetchProbeItem {
    u8 surf = 0;
    u8 mip = 0;
    u8 bx = 0;
    u8 by = 0;
    bool is_parent = false;
};

struct L1Way {
    bool valid = false;
    u16 tag = 0;  // 11-bit
    u8 rrpv = 3;  // 2-bit SRRIP (0..3)
};

struct MshrEntry {
    bool valid = false;
    u32 phys_addr = 0;
    u8 mip = 0;
    bool is_prefetch = false;
    u8 gen = 0; // 1-bit generation
    bool req_sent = false;
    bool fill_arrived = false;
    u8 num_reqs = 0;
    BlockReq reqs[4]{};
};

struct BankItem {
    bool is_walk = false;
    bool is_prefetch = false;
    u32 addr = 0;
    u8 id = 0;      // mshr_id or walker_slot
    u8 gen = 0;
    bool walk_is_dir = false;
    u16 walk_key = 0;
};

struct SramBank {
    std::deque<BankItem> fifo; // 4 entries
    bool active = false;
    BankItem cur{};
    u8 access_rem = 0;   // access cycles remaining before ready for return bus
    bool ready_for_bus = false;
    bool on_bus = false;
    u8 recovery_rem = 0; // recovery cycles remaining after return bus finishes
    bool last_was_walk = false;
    u8 extra_class_rec = 0;
};

struct MemRecord {
    bool active = false;
    bool completed = false;
    bool upgraded = false;
    u8 gen = 0;
};

struct ReturnBusState {
    bool busy = false;
    u8 beats_rem = 0;
    u8 bank_id = 0;
    BankItem item{};
    u8 idle_cycles = 100; // cycles since last transfer ended
    bool has_last = false;
    u8 last_bank = 0;
    u8 last_class = 0; // 0=demand, 1=prefetch, 2=walk
    u8 bank_ptr = 0;   // 2-bit round-robin bank selection pointer
    u8 walk_burst = 0; // 2-bit walk burst counter
};

class SimCore {
public:
    SimCore();
    void config_reset();
    void soft_reset();
    void write_imem(u8 stream, u16 idx, u32 word);
    void write_config(u16 idx, u32 val);
    void start_run();

    // Register reads
    u32 status_word() const;
    u32 ops_count(u8 s) const { return shaders_[s].ops; }
    u32 digest_word(u8 s) const { return shaders_[s].digest; }
    u32 ckpt_count() const { return static_cast<u32>(ckpts_.size()); }
    u32 read_ckpt_word(u32 idx, u32 word) const;
    bool is_busy() const { return busy_; }
    void flag_err() { err_ = true; }

private:
    void tick();
    void step_shader(u8 s);
    void step_frontend();
    void step_translation();
    void step_prefetcher();
    void step_cache();
    void step_memory();

    // Functional helpers
    static DecodedInsn decode_word(u32 raw, u16 pc);
    static void compute_lodcalc(u32 ra, u32 rb, GradState& out_grad, u32& out_rd);
    static u32 fnv_step(u32 h, u8 tag, u32 val);
    u8 read_texel(u8 s, u8 m, i32 x, i32 y) const;
    u32 eval_bilin(u8 s, u8 m, i32 x, i32 y, u32 fu, u32 fv) const;
    void eval_sample_functional(const SampleReq& req, u32& scalar_res, u16 quad_res[4]) const;
    void expand_pass_blocks(const SampleReq& req, ExpanderPass& out) const;
    bool is_zero_tile(u8 s, u8 tx, u8 ty) const;
    u16 ptmap_lookup(u16 vtile) const;
    static u8 l1_set_index(u32 a);
    static u16 l1_tag(u32 a);
    static u8 sram_bank(u32 a);
    static u8 plru_victim(u32 bits, int ways);
    static u32 plru_touch(u32 bits, int ways, u8 way);

    // Config state (retained across soft reset, cleared by config reset)
    struct SurfCfg {
        bool virt = false;
        bool clamp = false;
    };
    std::array<SurfCfg, 4> surf_cfg_{};
    std::array<std::array<u32, 8>, 4> zmask_{};
    std::array<u16, 8192> ptmap_{};
    std::array<bool, 8192> ptmap_custom_{};

    // Control/status flags
    bool busy_ = false;
    bool done_ = false;
    bool limit_hit_ = false;
    bool err_ = false;
    u32 cyc_ = 0;
    std::vector<Checkpoint> ckpts_;

    // Shaders
    std::array<ShaderState, 2> shaders_{};

    // 13 Skid Buffers (ready/valid links)
    std::array<SkidBuf<SampleReq>, 2> link_shader_req_{};
    std::array<SkidBuf<SampleReply>, 2> link_shader_rep_{};
    std::array<SkidBuf<BlockReq>, 2> link_demand_blk_{};
    SkidBuf<BlockRet> link_blk_ret_{};
    SkidBuf<PrefetchReq> link_prefetch_{};
    SkidBuf<MemReq> link_mem_req_{};
    SkidBuf<UpgradeReq> link_upgrade_{};
    SkidBuf<FillRet> link_fill_ret_{};
    SkidBuf<WalkReq> link_walk_req_{};
    SkidBuf<WalkRet> link_walk_ret_{};

    // Shared front-end & multi-pass
    u8 fe_credits_ = 6;
    std::deque<SampleReq> recirc_fifo_; // 6 entries
    u8 fe_burst_cnt_ = 0;               // 3-bit burst counter
    u8 fe_ingress_sel_ = 0;             // 1-bit stream selection
    std::optional<ExpanderPass> pass_exp_;
    std::optional<ExpanderPass> pass_exp2_;
    std::optional<ExpanderPass> splitter_;
    std::optional<XlatItem> dedup_stage_;
    std::deque<XlatItem> drain_queue_;  // 2 entries (+ dedup output)
    std::array<CompSlot, 12> comp_table_{};
    u8 blend_stream_sel_ = 0;
    std::optional<u8> accum_active_slot_; // shared iterative accumulator/blend lock
    BlendStage blend_s1_{};
    BlendStage blend_s2_{};
    std::array<ZeroBypassStage, 4> zero_pipe_{};

    // Translation: 16-entry TLB, 8-entry Dir Cache, 4-slot Walker
    std::array<TlbEntry, 16> tlb_{};
    u16 tlb_plru_ = 0; // 15 bits
    std::array<DirEntry, 8> dir_cache_{};
    u8 dir_plru_ = 0;  // 7 bits
    std::array<WalkerSlot, 4> walker_{};
    std::optional<XlatItem> xlat_stage_; // 1-cycle virtual TLB lookup stage

    // Prefetcher: 16-entry FHT, 1 parent staging slot, 4-entry probe queue, probe spacing
    std::array<FhtEntry, 16> fht_{};
    std::optional<PrefetchProbeItem> parent_stage_;
    std::deque<PrefetchProbeItem> pf_probe_q_; // 4 entries
    u8 pf_probe_spacing_ = 0;

    // L1 Cache & 8 MSHRs
    std::array<std::deque<BlockReq>, 2> l1_demand_fifo_{}; // 4 entries each
    std::array<std::array<L1Way, 4>, 64> l1_tags_{};
    std::array<MshrEntry, 8> mshrs_{};
    std::deque<FillRet> fill_ret_fifo_; // 4 entries
    u8 l1_port_busy_ = 0; // 2-cycle port occupancy
    u8 l1_stream_sel_ = 0;
    // Active L1 operation completing on port cycle 2
    enum class L1OpKind : u8 { NONE, DEMAND, PREFETCH, FILL };
    L1OpKind l1_op_kind_ = L1OpKind::NONE;
    BlockReq l1_cur_demand_{};
    PrefetchReq l1_cur_pf_{};
    FillRet l1_cur_fill_{};
    // Fill fanout sequencer
    bool fanout_active_ = false;
    u8 fanout_mshr_ = 0;
    u8 fanout_idx_ = 0;

    // Memory: 4 SRAM banks + 8 memory-side records + split return bus
    std::array<SramBank, 4> banks_{};
    std::array<MemRecord, 8> mem_recs_{};
    ReturnBusState rbus_{};
};
