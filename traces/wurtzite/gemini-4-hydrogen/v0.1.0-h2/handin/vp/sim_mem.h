#pragma once
#include "sim_core.h"
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace vp {

struct DramTimings {
    uint32_t tRCD = 6;
    uint32_t tRP = 6;
    uint32_t tRAS = 12;
    uint32_t tRTP = 4;
    uint32_t tWR = 11;      // WR cmd -> PRE cmd (verified: 20 - 9 = 11)
    uint32_t tRRD_S = 3;
    uint32_t tRRD_L = 5;
    uint32_t tCCD_S = 2;
    uint32_t tCCD_L = 4;
    uint32_t tWTR_S = 7;    // WR cmd -> RD cmd diff group
    uint32_t tWTR_L = 10;   // WR cmd -> RD cmd same group
    uint32_t tRTW = 6;      // RD cmd -> WR cmd
    uint32_t tFAW = 28;     // 4-ACT window
    uint32_t tRL = 4;       // RD cmd -> read data ready
    uint32_t tWL = 2;       // WR cmd -> write data commit
    uint32_t tXP = 6;       // PD exit wake cycles
    uint32_t open_row_idle = 13;
    uint32_t channel_idle = 10;
    uint32_t tREFI = 124;
    uint32_t tRFCsb = 16;
    uint32_t tRFCab = 36;
    uint32_t age_limit = 16;
    uint32_t wd_high = 6;
    uint32_t wd_low = 1;
};

struct CacheWay {
    bool valid = false;
    bool dirty = false;
    uint32_t tag = 0; // 11 bits p[15:5]
    std::array<uint32_t, 4> words{};
};

struct CacheSet {
    std::array<CacheWay, 4> ways{};
    uint8_t plru = 0; // 3 bits: bit0=root, bit1=left(0/1), bit2=right(2/3)
};

struct CachePortSlot {
    bool busy = false;
    bool is_write = false;
    uint32_t p_addr = 0; // 16-bit cached word addr
    uint8_t mask = 0;
    uint32_t data = 0;
    uint8_t stage = 0; // 0=fresh/lookup, 1=wait_refill, 2=hit_done
    bool resp_ready = false;
    uint32_t resp_word = 0;
};

struct CacheRefill {
    bool active = false;
    int core = 0;
    uint32_t set = 0;
    uint32_t way = 0;
    uint32_t tag = 0;
    uint32_t base_p = 0;
    bool req_sent = false;
    uint8_t recv_count = 0;
    std::array<uint32_t, 4> words{};
};

struct WriteBackBuf {
    bool active = false;
    uint32_t base_p = 0;
    uint8_t sent_count = 0;
    std::array<uint32_t, 4> words{};
};

struct CtrlPortOffer {
    bool valid = false;
    bool is_write = false;
    bool is_burst = false;
    uint32_t p_addr = 0;
    std::array<uint8_t, 4> masks{};
    std::array<uint32_t, 4> data{};
};

struct QueueEntry {
    uint64_t seq = 0;
    int source = 0; // 0, 1, 2(cache)
    uint32_t p_addr = 0;
    bool is_write = false;
    bool is_burst = false;
    std::array<uint8_t, 4> masks{};
    std::array<uint32_t, 4> data{};
    uint8_t age = 0; // 7-bit 0..127
    uint8_t beat_idx = 0;
    uint8_t beats_total = 1;
};

struct ReadPipeItem {
    uint32_t ready_cycle = 0;
    int source = 0;
    uint32_t word = 0;
    uint8_t beat_idx = 0;
    bool is_burst = false;
};

struct WritePipeItem {
    uint32_t commit_cycle = 0;
    uint32_t p_addr = 0;
    uint8_t mask = 0;
    uint32_t word = 0;
};

struct HotRowEntry {
    bool valid = false;
    uint32_t row = 0;
    uint8_t count = 0; // 7-bit 0..127
};

struct VictimEntry {
    uint8_t bank = 0;
    uint16_t row = 0;
    bool double_sided = false;
};

struct DramBank {
    bool open = false;
    uint32_t open_row = 0;
    uint32_t open_idle = 0;

    // Earliest cycle each command is legal
    uint32_t ready_act = 0;
    uint32_t ready_col = 0;
    uint32_t ready_pre = 0;
    uint32_t ready_ref = 0;

    // Rowhammer tracking
    uint8_t rolling_act = 0; // 6-bit
    std::array<HotRowEntry, 4> hot_table{};
};

struct MemorySystem : public MemSystemIf {
    DramTimings cfg{};
    std::array<uint32_t, 131072> mem_array{};

    // Direct core ports (combinational offer -> direct admission into queue)
    std::array<CtrlPortOffer, 2> direct_port{};
    std::array<bool, 2> direct_grant{};
    std::array<bool, 2> direct_resp_ready{};
    std::array<uint32_t, 2> direct_resp_word{};
    size_t start_queue_size = 0;

    // Shared 512B Data Cache
    std::array<CacheSet, 8> sets{};
    std::array<CachePortSlot, 2> cache_port{};
    CacheRefill refill{};
    WriteBackBuf wb_buf{};
    int miss_turn = 0;
    int miss_run = 0;

    // Port 2 (Cache <-> Controller)
    WriteBackBuf port2_wb_stage{};
    uint8_t port2_wb_fill = 0;
    CtrlPortOffer port2_offer{};
    bool port2_refill_resp_ready = false;
    uint32_t port2_refill_resp_word = 0;

    // Controller Queue & Admission
    std::vector<QueueEntry> queue; // max 8
    uint64_t next_seq = 1;
    int adm_ptr = 0;
    bool write_drain = false;
    uint64_t burst_owner_seq = 0;

    // DRAM Rank & Banks
    std::array<DramBank, 4> banks{};
    std::array<uint32_t, 2> grp_ready_act{};
    std::array<uint32_t, 2> grp_ready_rd{};
    std::array<uint32_t, 2> grp_ready_wr{};
    std::array<uint32_t, 2> grp_ready_wtr{}; // WR->RD in group
    uint32_t chan_ready_rd_after_wr = 0;
    uint32_t chan_ready_wr_after_rd = 0;
    uint32_t chan_ready_rd_any = 0;
    uint32_t chan_ready_wr_any = 0;
    std::deque<uint32_t> act_history; // last 4 ACT cycles for tFAW

    uint32_t chan_idle_cnt = 0;
    bool power_down = false;
    uint32_t wake_rem = 0;
    bool waking = false;

    // Refresh
    uint32_t ref_timer = 0;
    uint8_t ref_debt = 0; // 0..7
    bool ref_drain_latch = false;
    uint8_t ref_bank_cursor = 0;
    std::array<uint8_t, 4> ref_round{};
    uint32_t ref_busy_until = 0;
    uint32_t ref_all_busy_until = 0;
    std::array<uint32_t, 4> bank_ref_done{};

    // Rowhammer victim queue
    std::deque<VictimEntry> victim_queue; // max 4
    uint32_t rh_busy_until = 0;

    // Pipelines
    std::vector<ReadPipeItem> read_pipe;
    std::vector<WritePipeItem> write_pipe;

    void reset();
    void prepare_port_grants(bool core0_wants_direct, bool core1_wants_direct);
    void tick(uint32_t cycle);
    bool has_pending_work() const;

    // MemSystemIf
    bool can_accept_req(int core, uint32_t word_addr) const override;
    bool send_read(int core, uint32_t word_addr) override;
    bool send_write(int core, uint32_t word_addr, uint8_t mask, uint32_t data) override;
    bool poll_read_resp(int core, uint32_t& out_word) override;

private:
    static uint32_t to_phys(uint32_t byte_addr);
    int find_way(uint32_t set_idx, uint32_t tag) const;
    uint32_t select_victim_way(uint32_t set_idx) const;
    void update_plru(uint32_t set_idx, uint32_t way);
    bool conflicts_with_wb(uint32_t base_p) const;
    void finish_cache_slot(int c);
    void tick_cache(uint32_t cycle);
    void tick_controller(uint32_t cycle);
    void record_activation(int b, uint32_t row, uint32_t cycle);
};

} // namespace vp
