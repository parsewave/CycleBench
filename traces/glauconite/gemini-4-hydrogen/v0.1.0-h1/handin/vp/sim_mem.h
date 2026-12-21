#pragma once
#include "sim_types.h"
#include "sim_core.h"
#include <array>
#include <deque>

namespace vp {

struct SharedDivider {
    uint8_t busy = 0;      // 5-bit countdown [0..19]
    int8_t owner = -1;     // 0, 1, 2 or -1
    uint8_t cur = 1;       // arbitration cursor (verified init = 1!)
    std::array<uint8_t, 3> bal{}; // 6-bit deficit balance [0..63]

    void reset();
    void step(std::array<Core, 3>& cores);
};

// Inclusive Shared L2 Way
struct L2Way {
    bool valid = false;
    bool dirty = false;
    bool ref = false;
    uint8_t tag = 0;       // addr[15:10] (6 bits)
    CohState dir_state = CohState::I; // I, S, E, M (for dir presence/exclusivity)
    uint8_t sharers = 0;   // 3-bit sharer mask (bits 0,1,2)
    uint8_t owner = 0;     // 2-bit owner id (when E/M or dirty owner)
    uint8_t rrpv = 3;      // 2-bit [0..3]
    std::array<uint8_t, 16> data{};
};

// 8 pending entries in Directory
struct DirPendingEntry {
    bool valid = false;
    uint32_t avail_tick = 0;
    NetMsg msg{};
    uint8_t age = 0;       // 5-bit [0..31]
    uint8_t tier = 1;      // 0..3
};

// 4 active miss records in Directory
struct DirMissRec {
    bool active = false;
    uint8_t rec_id = 0;
    NetMsg req{};
    uint16_t line = 0;
    uint8_t set = 0;
    int8_t way = -1;       // pinned way at record allocation
    uint8_t fill_rrpv = 2;
    uint8_t lookup_delay = 0; // L2 tag lookup cycles before issuing Fwd/Inv/DRAM
    uint32_t resp_avail_tick = 0;
    uint8_t delay = 0;     // L2 fill/read cycles before sending response
    bool need_fwd_or_inv = false; // issue Fwd/Inv after lookup_delay
    bool need_dram = false;
    bool dram_sent = false;
    bool dram_done = false;
    bool waiting_acks = false;
    uint8_t acks_pending = 0;   // bitmask or count of expected peer responses/invs
    bool is_fwd_gets = false;
    uint8_t fwd_owner = 0;
    bool is_fwd_inv_write = false;
    uint8_t inv_mask = 0;
    CohState inv_dir_state = CohState::I;
    bool need_victim_evict = false;
    uint16_t victim_line = 0;
    bool victim_dirty = false;
    uint8_t victim_inv_mask = 0; // pending back-invalidation acks for victim
    bool waiting_victim_acks = false;
    bool waiting_wbb = false;
    std::array<uint8_t, 16> data{};
    std::array<uint8_t, 16> victim_data{};
    bool data_dirty = false;
    bool victim_data_dirty = false;
    bool waiting_lease = false;
};

struct WbbEntry {
    bool valid = false;
    uint32_t avail_tick = 0;
    bool ready = false; // data ready (vs reserved awaiting owner data)
    uint16_t line = 0;
    std::array<uint8_t, 16> data{};
    bool sent_to_dram = false;
};

struct DirResEntry {
    bool valid = false;
    uint16_t line = 0;
    uint8_t owner = 0;
    uint8_t lease_timer = 0; // 5-bit [0..31]
};

struct DramReq {
    bool valid = false;
    uint32_t avail_tick = 0;
    bool is_write = false;
    uint16_t line = 0;
    uint8_t bank = 0;
    uint16_t row = 0;
    uint8_t orig_core = 0;
    uint8_t rec_id = 0;     // for reads -> Dir miss record
    bool batch_mark = false;
    std::array<uint8_t, 16> data{};
};

struct DramResp {
    bool valid = false;
    uint32_t avail_tick = 0;
    bool is_write = false;
    uint16_t line = 0;
    uint8_t rec_id = 0;
    std::array<uint8_t, 16> data{};
};

struct DramBank {
    int16_t open_row = -1;     // -1 = closed, else 0..63
    uint8_t cmd_timer = 0;     // cycles remaining until idle / ready for next cmd
    uint32_t last_act_tick = 0;// for tRAS
    uint32_t last_cas_tick = 0;// for tRTP
    bool refreshing = false;
    bool precharging = false;
    bool activating = false;
};

struct DramController {
    std::array<uint8_t, kMemBytes>* mem = nullptr;

    std::deque<DramReq> req_skid{};   // 2-entry skid buffer
    std::deque<DramReq> batch_q{};    // 6-entry marked batching queue
    std::array<uint8_t, 3> core_batch_load{};
    bool write_drain_mode = false;
    uint8_t bank_cursor = 0;

    std::array<DramBank, 4> banks{};
    uint8_t data_bus_busy = 0;        // burst cycles remaining
    bool bus_dir_write = false;
    uint8_t turnaround_timer = 0;     // 4-bit tWTR/tRTW timer
    std::array<uint32_t, 4> act_hist{}; // 4 timestamps for tFAW
    uint8_t act_hist_cnt = 0;
    uint8_t act_hist_ptr = 0;

    std::deque<DramResp> resp_fifo{}; // 8-entry response FIFO
    std::deque<DramResp> resp_skid{}; // 2-entry response skid

    // Staggered refresh
    uint8_t ref_timer = 0;            // 8-bit timer -> fires every 128 ticks (1..128)
    uint8_t ref_bank_ptr = 0;         // rotating 0..3
    std::array<uint8_t, 4> ref_debt{};// 4x 3-bit postponement debt [0..7]

    void reset(std::array<uint8_t, kMemBytes>* m);
    bool can_accept_req() const { return req_skid.size() < 2; }
    void push_req(const DramReq& r) { req_skid.push_back(r); }
    void step(uint32_t tick);
};

struct MemorySystem {
    SharedDivider divider{};
    DramController dram{};

    // Interconnect: 4 ports (0,1,2=cores, 3=dir)
    // Dir TX queues per dst (0,1,2) per VC (1,2), depth 2
    std::array<std::array<std::deque<NetMsg>, 3>, 3> dir_tx_q{};
    // Dir RX FIFOs per VC (0,1,2), depth 2, 2 credits each
    std::array<std::deque<NetMsg>, 3> dir_rx_fifo{};
    std::array<uint8_t, 3> dir_rx_credits{};
    std::array<uint8_t, 4> dst_sel_cursor{}; // per destination source-selection cursor

    // Inclusive Shared L2 (64 sets x 4 ways) & Directory
    std::array<std::array<L2Way, 4>, 64> l2{};
    uint16_t psel = 512;       // 10-bit [0..1023], init 512 (>=512 SRRIP, <512 BRRIP)
    uint8_t bimodal_ctr = 0;   // 5-bit [0..31], init 0

    std::deque<DirPendingEntry> pending{}; // max 8 entries
    std::array<uint8_t, 3> dir_bal{};      // 6-bit deficit balance per core
    uint8_t dir_arb_cur = 0;

    std::array<DirMissRec, 4> records{};
    std::deque<WbbEntry> wbb{};            // max 4 entries
    bool wbb_draining = false;

    // Reservations & starvation
    std::array<DirResEntry, 3> dir_res{};
    std::array<uint8_t, 3> starve_ctr{};   // 4-bit [0..15] per core

    // ECC Scrub Patrol
    uint8_t ecc_timer = 0;     // 7-bit free-running [0..127]
    uint8_t ecc_pending = 0;   // 3-bit [0..7]
    uint16_t ecc_cursor = 0;   // 0..255 (64*4 lines)
    uint8_t ecc_busy = 0;      // cycles occupying L2/Dir port (2 cycles per scrub)

    void reset(std::array<uint8_t, kMemBytes>* m);
    void step(uint32_t tick, std::array<Core, 3>& cores);
    void flush_all_dirty(std::array<Core, 3>& cores);

private:
    void step_crossbar(uint32_t tick, std::array<Core, 3>& cores);
    void step_ecc_and_dir_rx(uint32_t tick);
    void step_directory(uint32_t tick, std::array<Core, 3>& cores);
    void step_wbb(uint32_t tick);
    void step_cores_cache(uint32_t tick, std::array<Core, 3>& cores);

    int find_l2_way(uint8_t set, uint8_t tag) const;
    int pick_l2_victim(uint8_t set);
    uint8_t get_l2_insert_rrpv(uint8_t set, bool is_miss_update);
    bool line_has_active_record(uint16_t line, int exclude_rec = -1) const;
    bool enqueue_dir_tx(uint32_t tick, uint8_t dst, uint8_t vc, NetMsg m);
};

} // namespace vp
