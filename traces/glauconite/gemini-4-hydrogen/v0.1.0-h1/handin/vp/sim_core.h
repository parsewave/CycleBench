#pragma once
#include "sim_types.h"
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace vp {

struct PipeSlot {
    bool valid = false;
    uint32_t pc = 0;
    DecodedInsn insn{};
    uint32_t val_a = 0;
    uint32_t val_b = 0;
    uint32_t result = 0; // ALU / X2 / DIV / LOAD result ready for writeback
    uint32_t next_pc = 0;
    bool writes_rd = false;
    uint32_t rd = 0;

    // Speculative BP state captured in F
    bool pred_taken = false;
    uint32_t pred_target = 0;
    bool pred_btb_hit = false;
    uint8_t pred_ghr = 0;      // GHR BEFORE this instruction shifted it
    uint8_t pred_ras_top = 0;
    uint8_t pred_ras_depth = 0;

    // Execution control flags
    bool div_requested = false;
    bool div_done = false;
    uint8_t div_dur = 0;
    bool mem_done = false;
};

struct BtbEntry {
    bool valid = false;
    uint8_t tag = 0;     // pc[9:4]
    uint16_t target = 0; // 10-bit
    uint8_t type = 0;    // 0=BRANCH, 1=JMP, 2=CALL, 3=RET
};

struct BranchPredictor {
    uint8_t ghr = 0; // 8-bit speculative
    std::array<uint8_t, 64> bimodal{};  // 64x2b init 01
    std::array<uint8_t, 256> gshare{};  // 256x2b init 01
    std::array<uint8_t, 64> chooser{};  // 64x2b init 10 (10/11=gshare, 00/01=bimodal)
    std::array<BtbEntry, 16> btb{};
    std::array<uint16_t, 4> ras{};
    uint8_t ras_top = 0;
    uint8_t ras_depth = 0;

    void reset();
};

struct SbEntry {
    bool valid = false;
    uint32_t avail_tick = 0;
    uint32_t word_addr = 0; // byte addr & 0xFFFC
    uint16_t line = 0;      // addr[15:4]
    uint32_t data = 0;      // 32-bit word data aligned by byte lane
    uint8_t byte_mask = 0;  // 4-bit valid mask
};

struct PendingSnoopReply {
    bool valid = false;
    uint32_t avail_tick = 0;
    NetMsg msg{};
};

enum class CohState : uint8_t { I = 0, S = 1, E = 2, M = 3 };

struct L1Way {
    CohState state = CohState::I;
    uint8_t tag = 0;        // addr[15:8]
    uint8_t rrpv = 3;       // 2-bit [0..3]
    bool prefetched = false;
    bool pref_used = false;
    std::array<uint8_t, 16> data{};
};

struct DemandMissRec {
    bool active = false;
    uint16_t line = 0;
    bool need_write = false; // GETM / UPGRADE / SCW
    bool is_lrw = false;
    bool is_scw = false;
    bool is_sb_drain = false;
    bool is_merged_pref = false; // waiting on pf_miss
    bool req_sent = false;
    uint32_t addr = 0;
    uint32_t store_val = 0;
    uint8_t store_mask = 0;
    bool scw_ok = false;
    bool waiting_victim = false;
};

struct DirtyVictimLatch {
    bool valid = false;
    uint16_t line = 0;
    std::array<uint8_t, 16> data{};
    bool wb_sent = false;
};

struct PrefStreamEntry {
    bool valid = false;
    uint16_t last_line = 0;
    int8_t stride = 0; // -4..+4
    uint8_t conf = 0;  // 0..3
    uint8_t rrpv = 3;  // 0..3
};

struct PrefMissRec {
    bool active = false;
    uint16_t line = 0;
    bool req_sent = false;
    bool done = false;
    CohState fill_state = CohState::S;
    std::array<uint8_t, 16> data{};
    bool merged_demand = false;
};

struct AccuracySlot {
    bool valid = false;
    bool used = false;
};

struct StridePrefetcher {
    std::array<PrefStreamEntry, 4> table{};
    PrefMissRec pref_miss{};
    bool has_second = false;
    uint16_t second_line = 0;
    std::array<AccuracySlot, 16> window{};
    uint32_t win_issued = 0;
    uint8_t win_ptr = 0;
    uint8_t cooldown = 0; // 5-bit timer [0..31]
    bool degree2 = false;

    void reset();
    void update_accuracy_regime();
    void record_issued(uint16_t line);
    void record_used();
    void record_unused_evict();
};

struct LsuSkidOp {
    bool valid = false;
    uint32_t op = 0;
    uint32_t addr = 0;     // aligned (word or halfword)
    uint32_t word_val = 0; // for STW/STH/SCW
    uint8_t byte_mask = 0; // 4-bit mask in 32-bit word
    uint8_t stay_cycles = 0; // minimum 3 cycles in M (+2 stall -> ready when 0)
    bool done = false;
    uint32_t load_val = 0;
    bool issued_to_cache = false;
    bool waiting_miss = false;
    bool waiting_sb = false;
    bool waiting_lrw_reg = false;
    bool is_sb_op = false;
    uint8_t res_delay = 0;
};

struct Core {
    uint8_t id = 0;
    const std::array<uint32_t, kMaxWordsPerCore>* text = nullptr;

    std::array<uint32_t, 16> regs{};
    uint32_t fetch_pc = 0;
    bool finished = false;
    bool faulted = false;
    uint32_t retired = 0;
    uint32_t target_ops = 0;
    uint32_t last_ckpt_tick = 0;
    uint32_t frozen_total = 0;

    PipeSlot F_slot{};
    PipeSlot D_slot{};
    PipeSlot X1_slot{};
    PipeSlot X2_slot{};
    PipeSlot M_slot{};
    PipeSlot W_slot{};

    BranchPredictor bp{};

    // Memory / L1D / SB / Prefetcher / Reservation
    std::deque<LsuSkidOp> lsu_skid{}; // max 2 entries
    bool m_in_skid = false;
    bool m_completed = false;
    uint32_t m_result = 0;
    uint8_t m_base_cycles = 0; // tracks 3-cycle minimum (+2) for current M op

    std::deque<SbEntry> sb{}; // max 6 entries
    bool sb_draining = false; // watermark hysteresis: trigger >=4, clear <=1
    uint8_t sb_drain_timer = 0; // +2 L1D write latency when hitting E/M

    std::array<std::array<L1Way, 4>, 16> l1d{};
    DemandMissRec miss{};
    DirtyVictimLatch victim{};
    PendingSnoopReply pending_snoop{};
    StridePrefetcher pref{};

    // Local reservation & exponential backoff
    bool res_valid = false;
    uint16_t res_line = 0;
    uint8_t fail_ctr = 0;      // 4-bit [0..15]
    uint8_t backoff_timer = 0; // 6-bit [0..63]
    bool lrw_reg_pending = false;

    // Interconnect queues on core port (queues to dst=3 dir)
    std::array<std::deque<NetMsg>, 3> tx_q{}; // per VC, depth 2 (all core msgs go to dst=3)
    std::array<std::deque<NetMsg>, 3> rx_fifo{}; // per VC, depth 2
    std::array<uint8_t, 3> rx_credits{}; // 2 credits each

    void reset(uint8_t cid, uint32_t target, const std::array<uint32_t, kMaxWordsPerCore>* insn_ptr);
    uint32_t read_reg(uint32_t r) const;
    int find_l1_way(uint16_t line) const;
    int pick_l1_victim(uint32_t set) const;
    void promote_l1(uint32_t set, int way);
    void install_l1_line(uint16_t line, CohState st, const std::array<uint8_t, 16>& data, bool pref, uint8_t init_rrpv);
    bool prepare_l1_miss_victim(uint16_t line);
    bool l1_can_evict_way(uint32_t set, int way) const;

    // Pipeline step helpers
    void step_wb(uint32_t tick, std::vector<CkptRecord>& ckpts);
    void step_xbar_rx(); // process incoming VC1/VC2 messages at core
    void step_cache_and_sb();
    void step_pipeline(uint32_t tick, bool& req_div, uint8_t& div_dur_out);
};

} // namespace vp
