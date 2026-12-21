#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace vp {

struct CheckpointRecord {
    uint32_t core;
    uint32_t index;
    uint32_t delta;
    uint32_t crc;
};

struct DecodedInsn {
    uint32_t pc = 0;
    uint32_t raw_encoding = 0;     // expanded 32-bit encoding
    uint32_t pred_succ = 0;
    uint8_t width = 4;
    bool illegal = false;
    bool ebreak = false;
    bool fence = false;
    bool fence_i = false;
    bool is_cond = false;
    bool is_jal = false;
    bool is_jalr = false;
    bool is_load = false;
    bool is_store = false;
    uint8_t mem_size = 0;          // 1, 2, 4
    bool mem_unsigned = false;
    uint8_t rd = 0;
    uint8_t rs1 = 0;
    uint8_t rs2 = 0;
    int32_t imm = 0;
    uint8_t opcode = 0;
    uint8_t funct3 = 0;
    uint8_t funct7 = 0;
};

struct BhtEntry {
    bool valid = false;
    uint32_t tag = 0;
    uint32_t target = 0;
    bool taken = false;
};

struct StoreFifoEntry {
    uint32_t word_addr = 0;
    uint8_t mask = 0;
    uint32_t data = 0;
};

// Abstract interface from Core to Memory System (Cache or Direct)
struct MemSystemIf {
    virtual ~MemSystemIf() = default;
    // Returns true if downstream accepted the request on this cycle.
    // For read: response returns asynchronously via poll_read_resp / read_ready.
    virtual bool can_accept_req(int core, uint32_t word_addr) const = 0;
    virtual bool send_read(int core, uint32_t word_addr) = 0;
    virtual bool send_write(int core, uint32_t word_addr, uint8_t mask, uint32_t data) = 0;
    virtual bool poll_read_resp(int core, uint32_t& out_word) = 0;
};

struct Core {
    int id = 0;
    std::array<uint32_t, 4096> imem{};
    std::array<uint32_t, 32> regs{};

    uint32_t retired = 0;
    uint32_t ckpt_index = 0;
    uint32_t last_ckpt_cycle = 0;
    uint32_t crc_state = 0xffffffffu;
    bool halted = false;
    bool timeout_hit = false;

    // Fetch & Front-end
    uint32_t fetch_pc = 0;
    bool imem_wait = false;
    bool imem_stale = false;
    uint32_t imem_req_word_idx = 0;
    uint32_t imem_resp_word = 0;
    bool split_valid = false;
    uint32_t split_pc = 0;
    uint16_t split_low_half = 0;
    bool decode_valid = false;
    DecodedInsn decode_insn{};
    std::vector<DecodedInsn> fifo; // max 4
    std::array<BhtEntry, 16> bht{};

    // Execute & Retire
    bool exec_active = false;
    DecodedInsn exec_insn{};
    uint32_t exec_rem = 0;
    bool exec_wait_mem_resp = false;
    bool exec_wait_mem_send = false;
    bool exec_wait_fence = false;
    uint32_t exec_eff_addr = 0;
    uint32_t exec_word_addr = 0;
    uint8_t exec_saved_mask = 0;
    uint32_t exec_saved_data = 0;
    uint32_t exec_result = 0;
    uint32_t exec_actual_succ = 0;
    bool exec_cond_taken = false;
    uint32_t exec_cond_target = 0;
    bool exec_trap = false;

    bool retire_valid = false;
    DecodedInsn retire_insn{};
    uint32_t retire_eff_addr = 0;
    uint32_t retire_mem_operand = 0; // for CRC (right-justified loaded/stored val)
    uint32_t retire_result = 0;
    uint32_t retire_actual_succ = 0;
    bool retire_cond_taken = false;
    uint32_t retire_cond_target = 0;
    bool retire_trap = false;
    bool retire_push_store = false;
    StoreFifoEntry retire_store_entry{};

    // Data port & Store FIFO
    std::vector<StoreFifoEntry> store_fifo; // max 4
    bool held_store_offer = false;
    StoreFifoEntry held_store{};
    bool read_in_flight = false;
    uint8_t read_resp_source = 0; // 0=none, 1=cache, 2=direct, 3=invalid
    bool read_resp_ready = false;
    uint32_t read_resp_word = 0;

    void reset(int core_id);
    // Peek whether core intends to offer a direct (0x2xxxxxxx) request on this cycle
    bool peek_wants_direct() const;
    // Single clock tick at given cycle (1-based).
    void tick(uint32_t cycle, MemSystemIf& mem, std::vector<CheckpointRecord>& records);
    bool has_pending_work() const;

private:
    static DecodedInsn decode_half(uint32_t pc, uint16_t hw);
    static DecodedInsn decode_full(uint32_t pc, uint32_t raw);
    void crc_feed(uint32_t w);
    void start_execute(const DecodedInsn& insn, MemSystemIf& mem);
    void finish_load(uint32_t mem_word);
};

} // namespace vp
