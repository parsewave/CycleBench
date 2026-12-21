#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace vp {

struct DramReq {
    bool valid = false;
    uint8_t source = 0;      // 0 = core0 direct, 1 = core1 direct, 2 = cache
    uint32_t p_base = 0;     // 17-bit physical word addr (line-aligned if burst)
    bool is_write = false;
    bool is_burst = false;   // false=1 word, true=4 words
    std::array<uint8_t, 4> mask{};
    std::array<uint32_t, 4> data{};
};

struct DramResp {
    bool valid = false;
    uint8_t source = 0;
    uint32_t p_addr = 0;
    uint32_t data = 0;
    bool is_last = true;
};

struct QueueEntry {
    bool valid = false;
    uint8_t source = 0;
    uint32_t p_base = 0;
    bool is_write = false;
    bool is_burst = false;
    std::array<uint8_t, 4> mask{};
    std::array<uint32_t, 4> data{};
    uint8_t age = 0;         // 7-bit saturating (0..127)
    uint8_t beat_idx = 0;    // 0..3
    bool started = false;
    uint32_t free_after_cycle = 0; // nonzero => retiring, free when cycle > this (available for ADM at CAS+2)
};

struct BankState {
    bool open = false;
    uint16_t row = 0;        // 9-bit (0..511)
    uint32_t act_ready_cycle = 0;   // earliest cycle ACT allowed (tRP / tRFC / tRC)
    uint32_t cas_ready_cycle = 0;   // earliest cycle RD/WR allowed (tRCD)
    uint32_t pre_ready_cycle = 0;   // earliest cycle PRE allowed (tRAS / tWR)
    uint32_t last_cas_cycle = 0;    // for open-row idle timer
    bool had_access = false;
    uint8_t idle_timer = 0;         // 6-bit open-row idle timer

    // TRR per-bank state
    uint8_t rolling_acts = 0;       // 6-bit
    struct HotEntry {
        bool valid = false;
        uint16_t row = 0;
        uint8_t count = 0;          // 7-bit saturating
    };
    std::array<HotEntry, 4> hot_table{};
};

struct VictimEntry {
    bool valid = false;
    uint8_t bank = 0;
    uint16_t row = 0;
    bool double_sided = false;
};

struct ReadPipeSlot {
    bool valid = false;
    uint32_t ready_cycle = 0;
    uint8_t source = 0;
    uint32_t p_addr = 0;
    bool is_last = false;
};

struct WritePipeSlot {
    bool valid = false;
    uint32_t ready_cycle = 0;
    uint32_t p_addr = 0;
    uint8_t mask = 0;
    uint32_t data = 0;
};

class MemorySystem {
public:
    static constexpr uint32_t NUM_WORDS = 131072;

    // Timing constants
    static constexpr uint32_t T_RCD = 6;
    static constexpr uint32_t T_RP = 6;
    static constexpr uint32_t T_RAS = 12;
    static constexpr uint32_t T_RC = 18;
    static constexpr uint32_t T_CL = 6;
    static constexpr uint32_t T_CCD_S = 2;
    static constexpr uint32_t T_CCD_L = 4;
    static constexpr uint32_t T_RRD_S = 3;
    static constexpr uint32_t T_RRD_L = 5;
    static constexpr uint32_t T_FAW = 28;
    static constexpr uint32_t T_WTR_S = 7;
    static constexpr uint32_t T_WTR_L = 10;
    static constexpr uint32_t T_RTW = 6;
    static constexpr uint32_t T_WR_PRE = 11;
    static constexpr uint32_t T_RTP = 8;
    static constexpr uint32_t T_XP = 6;
    static constexpr uint32_t T_ROW_IDLE = 13;
    static constexpr uint32_t T_CHAN_IDLE = 11;
    static constexpr uint32_t T_REFI = 124;
    static constexpr uint32_t T_REFI_FIRST = 139;
    static constexpr uint32_t T_RFC_PB = 16;
    static constexpr uint32_t T_RFC_TRR = 14;
    static constexpr uint32_t STARVE_AGE = 28;

    std::array<uint32_t, NUM_WORDS> mem{};

    void reset();
    void preload_word(uint32_t p_addr, uint32_t val) {
        if (p_addr < NUM_WORDS) mem[p_addr] = val;
    }

    // Port 2 write-back staging buffer
    std::array<uint32_t, 4> wb_stage_data{};
    uint32_t wb_stage_p_base = 0;
    uint8_t wb_stage_fill = 0;
    bool wb_stage_full() const { return wb_stage_fill == 4; }
    bool push_wb_word(uint32_t p_base, uint8_t offset, uint32_t word);

    // Admission check & enqueue (for ports 0, 1, 2)
    // Port 2 refill request
    DramReq port2_refill_req;

    // Step one clock cycle; accepts direct requests from ports 0 and 1
    void tick(uint32_t cycle,
              const DramReq& port0_req, bool& port0_accepted,
              const DramReq& port1_req, bool& port1_accepted,
              bool& port2_refill_accepted,
              std::array<DramResp, 3>& out_resps);

    bool is_idle() const;

private:
    std::array<QueueEntry, 8> queue{};
    uint8_t adm_ptr = 0;
    int8_t burst_owner = -1;
    bool write_drain = false;

    std::array<BankState, 4> banks{};
    std::array<uint32_t, 4> act_hist{}; // last 4 ACT cycles
    uint8_t act_hist_count = 0;

    uint32_t group_act_ready[2]{0, 0};
    uint32_t chan_act_ready = 0;
    uint32_t group_cas_ready[2]{0, 0};
    uint32_t chan_cas_ready = 0;
    uint32_t rd_to_wr_ready = 0;
    uint32_t wr_to_rd_ready[2]{0, 0};

    // Power down
    bool power_down = false;
    uint32_t pd_wake_ready = 0;
    uint8_t chan_idle_cnt = 0;

    // Refresh
    uint32_t next_refi_cycle = T_REFI_FIRST;
    uint8_t ref_debt = 0;       // 3-bit (0..7)
    bool drain_latch = false;
    uint8_t bank_cursor = 0;    // 2-bit
    uint8_t pb_round = 0;       // 2-bit
    uint8_t pb_done_mask = 0;   // 4-bit mask of banks refreshed in current round
    uint32_t ref_active_until = 0;

    // TRR
    std::array<VictimEntry, 4> victim_q{};
    uint8_t trr_pending_extra = 0;

    std::vector<ReadPipeSlot> read_pipe;
    std::vector<WritePipeSlot> write_pipe;

    void record_activation(uint8_t bank, uint16_t row, uint32_t cycle);
    int queue_count() const;
    bool has_older_dep(int idx) const;
};

} // namespace vp
