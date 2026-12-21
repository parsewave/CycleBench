#pragma once
#include "cache.h"
#include "dram.h"
#include "isa.h"
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace vp {

struct Checkpoint {
    uint8_t core = 0;
    uint16_t idx = 0;
    uint32_t delta = 0;
    uint32_t crc = 0;
};

struct StoreEntry {
    uint32_t word_addr = 0;
    uint8_t mask = 0;
    uint32_t data = 0;
    bool is_cached = false;
};

class Core {
public:
    int id = 0;
    std::array<uint32_t, 4096> imem{};

    void reset(int core_id);
    bool is_halted() const { return halted; }
    bool is_port_idle() const {
        return store_fifo.empty() && !held_store_valid && !read_in_flight && !load_waiting_port;
    }

    // One clock cycle:
    // phase 1: handle responses from Direct DRAM and Cache
    // phase 2: advance execute/retire/fetch and generate new Direct/Cache offers
    void step_before_downstream(uint32_t cycle,
                                const DramResp& direct_resp,
                                const CachePortResp& cache_resp,
                                bool& out_timeout,
                                std::vector<Checkpoint>& out_ckpts);

    void step_port_offer(DramReq& out_direct_req, bool& want_direct,
                         CachePortReq& out_cache_req, bool& want_cache);

    void notify_direct_accepted();
    void notify_cache_accepted();

private:
    std::array<uint32_t, 32> regs{};
    uint32_t crc = 0xffffffffu;
    uint32_t retired = 0;
    uint16_t ckpt_idx = 0;
    uint32_t last_ckpt_cycle = 0;
    bool halted = false;

    // Fetch & predictor
    uint32_t fetch_pc = 0;
    bool pending_fetch = false;
    bool fetch_stale = false;
    uint32_t fetch_resp_word = 0;
    bool split_valid = false;
    uint16_t split_half = 0;
    uint32_t split_pc = 0;

    struct FifoItem {
        uint32_t pc = 0;
        DecodedInsn insn{};
        bool pred_taken = false;
        uint32_t pred_target = 0;
    };
    std::deque<FifoItem> fifo;

    struct BhtEntry {
        bool valid = false;
        uint32_t tag = 0;
        uint32_t target = 0;
        bool dir = false;
    };
    std::array<BhtEntry, 16> bht{};

    // Execute state
    bool exec_active = false;
    FifoItem exec_item{};
    int exec_rem = 0;
    uint32_t exec_rs1_val = 0;
    uint32_t exec_rs2_val = 0;
    uint32_t exec_eff_addr = 0;
    uint32_t exec_result = 0;
    uint32_t exec_npc = 0;
    bool exec_misaligned = false;
    bool exec_mem_started = false;

    // Store FIFO & Data Port
    std::deque<StoreEntry> store_fifo;
    bool held_store_valid = false;
    StoreEntry held_store{};
    bool held_store_offered_cache = false;
    bool held_store_offered_direct = false;

    bool load_waiting_port = false;
    bool load_waiting_cache = false;
    bool load_waiting_direct = false;
    uint32_t load_word_addr = 0;
    uint8_t load_fwd_mask = 0;
    uint32_t load_fwd_data = 0;

    bool read_in_flight = false;
    uint8_t read_source = 0; // 0=none, 1=direct, 2=cache
    bool read_data_ready = false;
    uint32_t read_mem_word = 0;

    bool cached_write_resp = false;

    uint32_t execute_alu(const DecodedInsn& d, uint32_t pc, uint32_t a, uint32_t b);
    uint32_t execute_mul(const DecodedInsn& d, uint32_t a, uint32_t b);
    uint32_t execute_div(const DecodedInsn& d, uint32_t a, uint32_t b);
    bool evaluate_branch(const DecodedInsn& d, uint32_t a, uint32_t b);
    uint32_t extract_load(uint8_t f3, uint8_t byte_off, uint32_t word);
    void compute_forwarding(uint32_t word_addr, uint8_t& out_mask, uint32_t& out_data) const;
};

} // namespace vp
