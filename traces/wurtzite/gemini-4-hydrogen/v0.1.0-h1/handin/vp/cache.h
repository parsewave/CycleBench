#pragma once
#include "dram.h"
#include <array>
#include <cstdint>

namespace vp {

struct CachePortReq {
    bool valid = false;
    uint32_t p_addr = 0; // 16-bit word address in cached space (0..0xffff)
    bool is_write = false;
    uint8_t mask = 0;    // 4-bit byte mask
    uint32_t wdata = 0;
};

struct CachePortResp {
    bool valid = false;
    bool is_write = false;
    uint32_t data = 0;
};

class SharedCache {
public:
    void reset();

    // Accept request if port slot is free
    bool try_accept(int port, const CachePortReq& req);
    bool port_busy(int port) const { return ports[port].valid; }
    bool is_idle() const {
        return !ports[0].valid && !ports[1].valid && !refill_active && !refill_resp_pending && !wb_active;
    }

    void tick(uint32_t cycle,
              MemorySystem& mem,
              const DramResp& dram_resp,
              bool port2_refill_accepted,
              std::array<CachePortResp, 2>& out_resps);

private:
    struct Way {
        bool valid = false;
        bool dirty = false;
        uint16_t tag = 0;
        std::array<uint32_t, 4> data{};
    };
    struct Set {
        std::array<Way, 4> ways{};
        uint8_t plru = 0; // bits: b0=root, b1=left{0,1}, b2=right{2,3}
    };
    std::array<Set, 8> sets{};

    struct PortSlot {
        bool valid = false;
        CachePortReq req{};
        uint8_t age_in_slot = 0;
        bool waiting_miss = false;
    };
    std::array<PortSlot, 2> ports{};

    // Weighted miss arbiter
    uint8_t arb_turn = 0;
    uint8_t arb_run = 0;

    // Refill engine
    bool refill_active = false;
    int refill_port = 0;
    uint8_t refill_set = 0;
    uint8_t refill_way = 0;
    uint16_t refill_tag = 0;
    uint8_t refill_word_pos = 0;
    std::array<uint32_t, 4> refill_buf{};
    bool refill_req_sent = false;
    bool refill_all_recvd = false;
    uint8_t refill_finish_delay = 0;

    // 1-cycle delayed completion response after refill installs line
    bool refill_resp_pending = false;
    int refill_resp_port = 0;
    CachePortResp refill_resp_val{};

    // One-line write-back buffer
    bool wb_active = false;
    uint32_t wb_p_base = 0;
    std::array<uint32_t, 4> wb_data{};
    uint8_t wb_cursor = 0;

    int find_way(uint8_t set_idx, uint16_t tag) const;
    uint8_t choose_victim(uint8_t set_idx) const;
    void update_plru(uint8_t set_idx, uint8_t way);
    void apply_store(uint8_t set_idx, uint8_t way, uint8_t off, uint8_t mask, uint32_t wdata);
};

} // namespace vp
