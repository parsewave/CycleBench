#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

struct TileDesc {
    uint32_t act = 0;
    uint32_t wt = 0;
    uint32_t idx = 0;
    uint32_t out = 0;
    uint32_t h = 0, w = 0, k = 0, ch_grp = 0;
    uint32_t act_row_stride_w = 0;
    uint32_t out_stride_w = 0;
    bool comp = false;
    bool gather = false;
    bool reuse = false;
    bool bypass = false;
    bool direct = false;
    uint32_t post = 0; // 0=PASS, 1=RELU, 2=QUANT
};

struct DmaDesc {
    uint32_t src = 0;
    uint32_t dst = 0;
    uint32_t lines_per_row = 0;
    uint32_t rows = 0;
    uint32_t src_row_stride_lines = 0;
    uint32_t dst_row_stride_lines = 0;
};

struct CkptRecord {
    uint32_t eng = 0;
    uint32_t idx = 0;
    uint32_t delta_cycles = 0;
    uint32_t crc = 0;
};

struct RobLine {
    bool valid = false;
    bool ready = false;
    uint32_t row = 0;
    uint32_t line_addr = 0;
    uint32_t ready_cycle = 0;
    std::array<uint32_t, 8> words{};
};

struct CacheLine {
    bool valid = false;
    uint32_t tag = 0;
    uint8_t rrpv = 3;
    uint8_t owner = 0;
    bool shared = false;
};

struct CacheMissReq {
    bool valid = false;
    uint32_t line_addr = 0;
    int eng = 0;
    int stream = 0; // 0=wt, 1=act, 2=idx
    uint32_t row = 0;
    bool gather_origin = false;
    int victim_way = -1;
    uint32_t skid_ready_cycle = 0;
};

struct CacheBank {
    // 32 sets per bank (bank b holds sets 2*i + b)
    std::array<std::array<CacheLine, 4>, 32> sets{};

    // Sleep / retention state
    uint32_t idle_cnt = 0;
    uint32_t hit_active_until = 0;
    bool sleeping = false;
    uint32_t wake_rem = 0;

    // Blocking miss controller
    // State: 0=IDLE, 1=AGING, 2=WAIT_MEM, 3=FILL
    int mshr_state = 0;
    CacheMissReq mshr{};
    uint32_t mshr_timer = 0;

    // 2-entry miss request skid buffer toward backing/external memory
    std::deque<CacheMissReq> miss_skid;

    // Round-robin between eng 0 and eng 1
    int arb_rr = -1;

    void reset();
};

struct BackingSram {
    // Single port, 6 cycles service time
    uint32_t busy_rem = 0;
    int arb_rr = -1;

    // Currently executing read/write
    bool active = false;
    int client = -1; // 0=cb0, 1=cb1, 2=e0_byp, 3=e1_byp, 4=acc_wr
    uint32_t addr = 0;
    int eng = 0;
    int stream = 0;
    uint32_t row = 0;
    CacheMissReq miss_req{};

    void reset();
};

struct MacBeat {
    bool valid = false;
    uint32_t pixel = 0;
    uint32_t out_addr = 0;
    uint32_t k = 0;
    bool first_nz = false;
    bool last_beat_of_pixel = false;
    bool all_zero_pixel = false;
    int32_t prod_sum = 0;
};

struct DirectWriteReq {
    bool valid = false;
    uint32_t out_addr = 0;
    uint32_t value = 0;
    uint32_t k = 0;
    uint32_t pixel = 0;
};

struct LoopSlot {
    bool valid = false;
    uint32_t wt = 0;
    uint32_t k = 0;
    bool comp = false;
    uint32_t epoch = 0;
    uint64_t last_used = 0;
    std::array<uint32_t, 8> words{};
};

struct CompRefillEntry {
    bool valid = false;
    bool ready = false;
    uint32_t seg_idx = 0;
    uint32_t line_addr = 0;
    uint32_t ready_cycle = 0;
    std::array<uint8_t, 32> bytes{};
};

struct CoalSlot {
    bool valid = false;
    bool req_sent = false;
    bool ready = false;
    uint32_t line_addr = 0;
    uint32_t refcount = 0;
    uint32_t ready_cycle = 0;
    std::array<uint32_t, 8> words{};
};

struct AsmEntry {
    bool is_zero = false;
    int slot = -1;
    uint32_t word_sel = 0;
    uint32_t ready_cycle = 0;
};

struct TileEngine {
    int id = 0;
    std::deque<TileDesc> desc_fifo;

    // Active descriptor state
    bool active = false;
    bool fifo_presented = false; // non-fall-through 1-cycle presentation
    bool drain_pending = false;  // 1-cycle final drain after last write
    TileDesc desc{};
    uint32_t total_pixels = 0;
    uint32_t total_taps = 0;

    // Stream prefetch cursors (line-level for STRIDED / DENSE)
    std::vector<std::pair<uint32_t, uint32_t>> act_line_seq; // (row, line_addr)
    size_t act_seq_idx = 0;
    bool act_req_done = false;
    std::deque<RobLine> act_rob; // capacity 4

    // For DENSE wt: track sequence of lines to fetch (handles normal & reuse k>8 tail!)
    std::vector<std::pair<uint32_t, uint32_t>> wt_line_seq; // (pixel_tag, line_addr)
    size_t wt_seq_idx = 0;
    bool wt_req_done = false;
    std::deque<RobLine> wt_rob; // capacity 2

    // GATHER state: 2-entry idx ROB, 4-entry coalescing table, 16-entry assembly FIFO
    uint32_t idx_req_line = 0;
    uint32_t idx_total_lines = 0;
    bool idx_req_done = true;
    std::deque<RobLine> idx_rob; // capacity 2
    std::array<CoalSlot, 4> coal{};
    std::deque<int> coal_fetch_q; // slot indices awaiting act read
    std::deque<AsmEntry> asm_fifo; // capacity 16
    uint32_t ins_r = 0, ins_c = 0, ins_t = 0, ins_j = 0;
    bool ins_done = true;

    // Loop buffer (4 fully associative 8-word slots, LRU)
    std::array<LoopSlot, 4> loop_buf{};
    uint64_t lb_use_seq = 0;
    int loop_mode = 0; // 0=NONE, 1=REPLAY, 2=CAPTURE
    int loop_slot = -1;
    uint32_t start_epoch = 0;
    uint32_t capture_count = 0;
    bool capture_saw_reload = false;
    bool capture_committed = false;
    bool capture_commit_stall = false;
    std::array<uint32_t, 8> capture_words{};

    // Compressed stream decoder state
    uint32_t comp_req_seg = 0;
    bool comp_wt_req_valid = false; // ready/valid request latch toward tile read port
    std::deque<CompRefillEntry> comp_refill; // 2-slot out-of-order refill buffer
    std::array<std::array<uint8_t, 32>, 3> comp_segs{};
    uint32_t comp_seg_head = 0;
    uint32_t comp_seg_count = 0;
    uint32_t comp_bit_pos = 0;
    bool comp_aligned_cross = false; // 1-cycle alignment completed for current straddling packet
    uint32_t comp_rem_vecs = 0;
    bool comp_decode_done = false;
    uint32_t comp_zrun_rem = 0;
    bool comp_sbm_active = false;
    uint32_t comp_sbm_mask = 0;
    uint32_t comp_sbm_lane_cur = 0;
    uint32_t comp_sbm_rem_bytes = 0;
    uint32_t comp_sbm_word = 0;
    struct DecWord {
        uint32_t word = 0;
        uint32_t ready_cycle = 0;
    };
    std::deque<DecWord> comp_dec_q; // 4-word decoded queue

    // Palette & background write pipeline (persists across descriptors)
    std::array<int8_t, 16> palette{};
    std::array<bool, 16> pal_busy{};
    bool pal_wr_active = false;
    uint32_t pal_wr_base = 0;
    uint32_t pal_wr_phase = 0;
    std::array<int8_t, 4> pal_wr_vals{};
    uint32_t epoch = 0;

    // Read port arbitration state (ring: act->idx->wt) + ready/valid hold
    int read_arb_last = 2;
    int held_read_stream = -1; // -1 = none, else held (with latched addr/row) until accepted
    uint32_t held_read_addr = 0;
    uint32_t held_read_row = 0;

    // Scanner state
    uint32_t r = 0, c = 0, t = 0;
    uint32_t p = 0;
    bool scan_done = false;
    bool pixel_had_nz = false;
    bool second_beat_pending = false;
    int32_t second_beat_sum = 0;
    uint32_t second_beat_lanes = 0;

    // 2-stage MAC pipeline + DIRECT accumulator & write holding
    MacBeat mac_s1{};
    MacBeat mac_s2{};
    uint32_t direct_acc = 0;
    DirectWriteReq direct_wr{};

    // MAC retention / sleep state
    uint32_t mac_idle_cnt = 0;
    bool mac_sleeping = false;
    uint32_t mac_wake_rem = 0;

    void reset(int eng_id);
    void start_desc(const TileDesc& d);
    bool is_draining(uint32_t cur_cycle) const;
    bool has_pending_reads(uint32_t cur_cycle) const;
    uint32_t comp_avail_bits() const;
    uint32_t comp_peek_bits(uint32_t offset, uint32_t n) const;
    uint32_t comp_get_bits(uint32_t n);
};

struct DeviceModel {
    static constexpr uint32_t MEM_SIZE = 1u << 24;
    static constexpr uint32_t CYCLE_CAP = 2000000;

    std::vector<uint8_t> mem;
    uint32_t max_cycles = CYCLE_CAP;

    // Result block
    uint32_t status = 0;
    uint32_t total_cycles = 0;
    std::array<uint32_t, 3> retired{};
    std::array<uint32_t, 3> crc_state{};
    std::array<bool, 3> crc_started{};
    std::array<uint32_t, 3> last_ckpt_cycle{};
    std::array<uint32_t, 3> ckpt_idx{};
    std::vector<CkptRecord> ckpts;

    std::array<TileEngine, 2> tiles;
    std::deque<DmaDesc> dma_fifo;

    // Local store bank arbitration (2 banks, 5 clients: e0_rd=0, e1_rd=1, e0_wr=2, e1_wr=3, dma_wr=4)
    std::array<int, 2> local_bank_rr{};

    // Read-only cache (2 banks) and Backing SRAM
    std::array<CacheBank, 2> cache_banks;
    BackingSram backing_sram;

    // Activity accumulator & throttle state
    uint32_t act_acc = 0;
    uint32_t throttle_tier = 0; // 0, 1, 2
    uint32_t throttle_phase = 0; // 0..3

    uint32_t cur_cycle = 0;

    DeviceModel();
    void reset();
    bool push_tile_desc(int eng, const uint32_t w[8]);
    bool push_dma_desc(const uint32_t w[5]);
    uint32_t crc_value(int eng) const;
    void crc_feed_byte(int eng, uint8_t b);
    void crc_feed_word(int eng, uint32_t v);
    void retire_tile_pixel(int eng, uint32_t k, uint32_t out_val, uint32_t cycle_now);
    uint32_t read_mem_word(uint32_t addr) const;
    void write_mem_word(uint32_t addr, uint32_t val);

    uint32_t run();
    void step_cycle();
};
