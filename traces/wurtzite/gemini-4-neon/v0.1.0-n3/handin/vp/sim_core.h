#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace sim {

constexpr uint32_t MAX_CYCLES = 200000;
constexpr uint32_t MAX_RETIRE = 8192;
constexpr uint32_t CKPT_INTERVAL = 256;
constexpr uint32_t IMEM_WORDS = 4096;
constexpr uint32_t DRAM_WORDS = 131072; // 512 KiB (4 banks x 512 rows x 64 words)

struct CheckpointRecord {
    uint32_t core;
    uint32_t idx;
    uint32_t delta;
    uint32_t crc;
};

enum class InsnKind : uint8_t {
    ILLEGAL,
    ALU,
    MUL,
    DIV,
    BRANCH,
    JAL,
    JALR,
    LOAD,
    STORE,
    FENCE,
    FENCE_I,
    EBREAK
};

struct DecodedInsn {
    InsnKind kind = InsnKind::ILLEGAL;
    uint32_t expanded = 0;
    uint8_t rd = 0;
    uint8_t rs1 = 0;
    uint8_t rs2 = 0;
    uint8_t funct3 = 0;
    uint8_t funct7 = 0;
    uint8_t len = 4;
    int32_t imm = 0;
};

struct FifoEntry {
    uint32_t pc = 0;
    uint32_t raw = 0;
    uint32_t pred_next_pc = 0;
    uint8_t len = 4;
};

struct BpEntry {
    bool valid = false;
    bool taken = false;
    uint32_t tag = 0;
    uint32_t target = 0;
};

struct StoreFifoEntry {
    uint32_t word_addr = 0; // byte address aligned to 4
    uint32_t data = 0;      // lane-positioned data
    uint8_t be = 0;         // 4-bit byte enable
    uint8_t path = 0;       // 1 = cached, 2 = direct
};

struct RetireEvent {
    bool valid = false;
    bool is_mem = false;
    bool is_store = false;
    bool is_branch = false;
    bool branch_taken = false;
    uint32_t pc = 0;
    uint32_t next_pc = 0;
    uint32_t expanded = 0;
    uint32_t mem_addr = 0;
    uint32_t mem_val = 0;
    uint32_t branch_target = 0;
    uint8_t rd = 0;
    uint32_t rd_val = 0;
    // For posted store entry into store FIFO at retirement
    StoreFifoEntry store_entry{};
};

enum class ReadSrc : uint8_t {
    NONE = 0,
    UNMAPPED = 1,
    DIRECT = 2,
    CACHED = 3
};

struct ExecState {
    bool active = false;
    FifoEntry fe{};
    DecodedInsn dec{};
    uint32_t rs1_val = 0;
    uint32_t rs2_val = 0;
    bool iter_active = false;
    uint32_t mul_mag = 0;
    int iter_rem = 0;
    uint32_t result = 0;
    // Load waiting state
    bool load_waiting = false;
    uint32_t load_addr = 0;
    uint32_t load_fwd_data = 0;
    uint8_t load_fwd_mask = 0;
};

struct DataOffer {
    bool valid = false;
    bool is_write = false;
    uint8_t path = 0; // 1 = cached, 2 = direct
    uint32_t word_addr = 0;
    uint32_t data = 0;
    uint8_t be = 0;
};

struct CoreState {
    uint32_t id = 0;
    std::array<uint32_t, 32> regs{};
    bool halted = false;

    // Fetch state
    uint32_t fetch_pc = 0;
    bool fetch_pending = false;
    bool fetch_stale = false;
    uint32_t fetch_req_pc = 0;
    uint32_t fetch_resp_word = 0;
    bool split_valid = false;
    uint16_t split_lo = 0;
    uint32_t split_pc = 0;

    // 4-entry completed-instruction FIFO
    std::array<FifoEntry, 4> fifo{};
    uint32_t fifo_head = 0;
    uint32_t fifo_count = 0;

    // 16-entry direct-mapped conditional branch predictor
    std::array<BpEntry, 16> bp{};

    // Execute state
    ExecState exec{};

    // Single instruction event slot for retirement
    RetireEvent retire{};

    // Per-core 4-entry posted store FIFO
    std::array<StoreFifoEntry, 4> store_fifo{};
    uint32_t sf_head = 0;
    uint32_t sf_count = 0;

    // Port tracking
    bool held_store_valid = false;
    DataOffer held_store{};
    bool read_in_flight = false;
    ReadSrc read_src = ReadSrc::NONE;
    bool read_resp_ready = false;
    uint32_t read_resp_word = 0;
    bool cached_wr_resp_pending = false;

    // Accounting & CRC
    uint32_t retired = 0;
    uint32_t ckpt_idx = 0;
    uint32_t last_ckpt_cycle = 0;
    uint32_t crc = 0xffffffffu;

    void reset(uint32_t core_id);
};

// --- Shared 512-byte Write-Back Data Cache ---
struct CacheLine {
    bool valid = false;
    bool dirty = false;
    uint16_t tag = 0; // p[15:5] (11 bits)
    std::array<uint32_t, 4> words{};
};

struct CacheSet {
    std::array<CacheLine, 4> ways{};
    uint8_t plru = 0; // 3 bits: bit0=root, bit1=left(0/1), bit2=right(2/3)
};

struct CachePortSlot {
    bool valid = false;
    bool is_write = false;
    bool hit_done = false;
    uint32_t hit_word = 0;
    uint32_t p_word = 0; // p[15:0]
    uint32_t data = 0;
    uint8_t be = 0;
    uint32_t accept_cycle = 0;
};

struct RefillEngine {
    bool active = false;
    bool sent_to_p2 = false;
    uint8_t owner = 0; // core 0 or 1
    uint8_t set = 0;
    uint8_t way = 0;
    uint16_t tag = 0;
    uint32_t line_p = 0; // p & ~3u
    uint8_t word_pos = 0; // 0..4 received
    std::array<uint32_t, 4> buf{};
    bool install_pending = false;
    uint32_t install_ready_cycle = 0;
};

struct WriteBackBuf {
    bool valid = false;
    uint32_t line_p = 0; // p & ~3u
    std::array<uint32_t, 4> words{};
    uint8_t cursor = 0; // 0..4 words streamed to Port 2 staging
};

struct DataCache {
    std::array<CacheSet, 8> sets{};
    std::array<CachePortSlot, 2> ports{};
    RefillEngine refill{};
    WriteBackBuf wb_buf{};
    // Weighted miss arbiter: turn (0 or 1), run count
    uint8_t arb_turn = 0;
    uint8_t arb_run = 0;

    // Port 2 interface (cache -> memory controller)
    bool p2_rd_valid = false;
    uint32_t p2_rd_line_p = 0;
    uint32_t p2_rd_ready_cycle = 0;
    // Port 2 write-back 4-word staging buffer
    uint32_t p2_wb_line_p = 0;
    std::array<uint32_t, 4> p2_wb_words{};
    uint8_t p2_wb_fill = 0; // 0..4
    uint32_t p2_wb_ready_cycle = 0;

    void reset();
};

// --- Memory Controller & Banked DRAM Rank ---
struct MemQueueEntry {
    bool valid = false;
    bool is_write = false;
    bool is_burst = false;  // false = 1-word direct, true = 4-word cache
    uint8_t source = 0;     // 0=core0, 1=core1, 2=cache
    uint32_t addr_p = 0;    // base physical word address (17 bits)
    std::array<uint32_t, 4> data{};
    std::array<uint8_t, 4> mask{};
    uint8_t age = 0;        // 7-bit saturating age (0..127)
    uint8_t beat_idx = 0;   // 0..3 next beat to issue
    uint64_t seq = 0;       // admission order
    uint32_t reusable_cycle = 0;
};

struct ReadPipeEntry {
    bool valid = false;
    uint8_t source = 0; // 0=core0, 1=core1, 2=cache
    uint8_t beat = 0;
    uint32_t data = 0;
    uint32_t deliver_cycle = 0;
};

struct WritePipeEntry {
    bool valid = false;
    uint32_t addr_p = 0;
    uint32_t data = 0;
    uint8_t mask = 0;
    uint32_t commit_cycle = 0;
};

struct HotRowEntry {
    bool valid = false;
    uint16_t row = 0;  // 9-bit row tag
    uint8_t count = 0; // 7-bit saturating count (0..127)
};

struct VictimEntry {
    bool valid = false;
    uint8_t bank = 0;
    uint16_t row = 0;
    bool double_sided = false;
    bool forced = false;
    uint16_t agg_row = 0;
};

struct DramBank {
    bool open = false;
    uint16_t open_row = 0;
    // Eligibility timestamps (earliest cycle command can issue)
    uint32_t next_act = 0;  // tRP, tRC, tRFC
    uint32_t next_col = 0;  // tRCD
    uint32_t next_pre = 0;  // tRAS, tRTP, WR->PRE
    uint32_t next_ref = 0;  // tRP, tRFC
    uint32_t open_idle = 0; // 6-bit open-row idle timer
    // Rowhammer / RFM per-bank state
    uint8_t raa = 0;        // 6-bit rolling accumulated ACT counter (0..63)
    std::array<HotRowEntry, 4> hot{};

    void reset();
};

struct MemSystem {
    std::array<MemQueueEntry, 8> queue{};
    uint8_t admit_ptr = 0; // rotating admission pointer (0..2)
    uint64_t next_seq = 1;
    bool write_drain = false;
    int burst_owner = -1; // queue slot index owning active 4-beat burst, or -1

    std::array<DramBank, 4> banks{};
    // Channel / bank-group timing trackers
    std::array<uint32_t, 2> next_act_bg{};  // tRRD_L same BG
    uint32_t next_act_any = 0;              // tRRD_S diff BG
    std::array<uint32_t, 4> faw_hist{};     // last 4 ACT cycles
    uint8_t faw_count = 0;

    std::array<uint32_t, 2> next_rd_bg{};   // tCCD_L / tWTR_L
    uint32_t next_rd_any = 0;               // tCCD_S / tWTR_S
    std::array<uint32_t, 2> next_wr_bg{};   // tCCD_L
    uint32_t next_wr_any = 0;               // tCCD_S / tRTW

    // Idle & Power-down state
    uint32_t chan_idle = 0; // 6-bit channel idle counter
    bool ppd = false;
    uint32_t wake_until = 0; // wake counter (tXP)

    // Refresh state
    uint32_t ref_timer = 0;
    uint8_t ref_debt = 0;       // 3-bit postponement debt (0..7)
    bool ref_drain = false;     // drain latch
    uint8_t ref_bank_cur = 0;   // 2-bit bank cursor
    uint8_t ref_pb_cnt = 0;     // 2-bit per-bank refresh round counter

    // Shared 4-entry victim queue for TRR / RFM
    std::array<VictimEntry, 4> victims{};
    uint8_t vic_head = 0;
    uint8_t vic_count = 0;

    // Data pipelines
    std::vector<ReadPipeEntry> rd_pipe;
    std::vector<WritePipeEntry> wr_pipe;

    void reset();
};

class SimDevice {
public:
    SimDevice();
    void reset();
    void write_imem(uint32_t core_id, uint32_t word_idx, uint32_t val);
    void write_dram(uint32_t word_idx, uint32_t val);
    void run();

    bool is_done() const { return done_; }
    bool is_timeout() const { return timeout_; }
    const std::vector<CheckpointRecord>& records() const { return records_; }

private:
    std::array<std::array<uint32_t, IMEM_WORDS>, 2> imem_{};
    std::array<uint32_t, DRAM_WORDS> dram_{};
    std::array<CoreState, 2> cores_{};
    DataCache cache_{};
    MemSystem mem_{};

    uint32_t cycle_ = 0;
    bool done_ = false;
    bool timeout_ = false;
    std::vector<CheckpointRecord> records_;

    void step_cycle();
    void deliver_mem_responses();
    void step_cache_start_of_cycle();
    void step_cache_lookup_and_refill();
    void step_core_stage1_retire_fetch_exec(CoreState& c, DataOffer& direct_offer, DataOffer& cache_offer);
    void accept_cache_offers(const std::array<DataOffer, 2>& cache_offers);
    void step_mem_admit(const std::array<DataOffer, 2>& direct_offers);
    void step_core_post_admit_fence(CoreState& c, bool was_exec_active);
    void step_mem_scheduler();
    bool is_system_drained() const;

    void on_bank_activate(uint8_t bank, uint16_t row);
    void on_bank_refresh(uint8_t bank, bool is_all_bank);
    void enqueue_victim(uint8_t bank, uint16_t row, bool double_sided, bool forced, uint16_t agg_row);

    static DecodedInsn decode_insn(uint32_t raw, uint8_t len);
    static void crc_feed(uint32_t& crc, uint32_t word);
    static uint32_t extract_load(uint32_t word, uint32_t addr, uint8_t funct3);
    static uint32_t merge_bytes(uint32_t old_w, uint32_t new_w, uint8_t be);
};

} // namespace sim
