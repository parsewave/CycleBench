#pragma once
#include "model_types.h"
#include <array>
#include <deque>
#include <vector>

namespace dvp {

// Read request source classification
enum ReqKind : u8 {
    REQ_NONE = 0,
    REQ_TILE_ACT = 1,
    REQ_TILE_WT = 2,
    REQ_TILE_IDX = 3,
    REQ_TILE_COMP = 4,
    REQ_CACHE_MISS = 5,
    REQ_DMA_RD = 6,
};

struct MemResp {
    bool valid = false;
    u32 line_addr = 0;
    u8 eng = 0;
    u8 kind = REQ_NONE;
    u8 slot = 0;
    std::array<u8, 32> data{};
};

// Local store bank arbiter clients: 0=e0_rd, 1=e1_rd, 2=e0_wr, 3=e1_wr, 4=dma_wr
struct LocalBank {
    u8 rr_ptr = 0;
};

// Read-Only Cache: 64 sets x 4 ways, 2 physical banks (set & 1)
struct CacheWay {
    bool valid = false;
    u16 tag = 0;
    u8 rrpv = 3;
    u8 owner = 0;
    bool shared = false;
    std::array<u8, 32> data{};
};

struct CacheMissCtrl {
    bool busy = false;
    u8 stage = 0; // 0=idle, 1=tag/lookup, 2=aging, 3=wait_mem_req, 4=wait_mem_resp, 5=fill
    u32 line_addr = 0;
    u8 eng = 0;
    u8 kind = REQ_NONE;
    u8 slot = 0;
    bool gather_origin = false;
    bool shared_fallback = false;
    u8 victim_way = 0;
    u8 timer = 0;
    std::array<u8, 32> fill_data{};
};

struct CacheBank {
    u32 inact = 0;
    bool sleeping = false;
    u8 wake_timer = 0;
    u8 rr_ptr = 0;
    CacheMissCtrl miss;
    // Hit response 2-cycle pipeline (3-cycle total cache hit latency: +1 over local 2-cycle)
    bool hit_s1_valid = false;
    MemResp hit_s1_resp{};
    bool hit_pend = false;
    MemResp hit_resp;
    // Cache miss 1-cycle return register
    bool miss_resp_valid = false;
    MemResp miss_resp{};
    // 2-entry miss request skid buffer toward backing/external memory
    struct MissReq {
        u32 line_addr = 0;
        u8 bank = 0;
        u8 eng = 0;
        bool gather_origin = false;
    };
    std::deque<MissReq> miss_skid;
};

// Tile engine Loop Buffer slot
struct LoopSlot {
    bool valid = false;
    u32 wt = 0;
    u8 k = 0;
    bool comp = false;
    u8 epoch = 0;
    u32 lru_stamp = 0;
    std::array<u32, 8> words{};
};

// STRIDED act ROB (4 entries) / DENSE wt ROB (2 entries) / IDX ROB (2 entries)
struct LineRobEntry {
    bool valid = false;
    bool ready = false;
    u32 line_addr = 0;
    std::array<u8, 32> data{};
};

// GATHER coalescing table entry (4 entries, up to 8 merged taps)
struct CoalSlot {
    bool valid = false;
    bool ready = false;
    bool issued = false;
    u32 line_addr = 0;
    u8 ref_cnt = 0;
    u32 alloc_seq = 0;
    std::array<u8, 32> data{};
};

// GATHER assembly FIFO entry (16 entries)
struct AsmEntry {
    bool is_zero = false;
    u8 slot = 0;
    u8 word_sel = 0;
};

// COMP decoder state
struct CompState {
    // 3-segment circular 768-bit buffer
    std::array<bool, 3> seg_valid{};
    std::array<std::array<u8, 32>, 3> seg_data{};
    u8 seg_head = 0;
    u8 seg_count = 0;

    // 2-slot out-of-order refill buffer
    struct RefillSlot {
        bool valid = false;
        bool ready = false;
        u32 line_addr = 0;
        u32 seq = 0;
        std::array<u8, 32> data{};
    };
    std::array<RefillSlot, 2> refill{};
    u32 next_fetch_addr = 0;
    u32 next_fetch_seq = 0;
    u32 next_commit_seq = 0;

    u16 bit_pos = 0;          // 0..255 within seg_head
    bool align_done = false;  // 1-cycle segment alignment completed for current spanning pkt
    u32 rem_vecs = 0;

    // Multi-cycle packet unpacking state
    u8 zrun_rem = 0;
    u8 sbm_active = 0;        // remaining SBM4 unpack cycles
    u8 sbm_mask = 0;
    u32 sbm_word = 0;
    u8 sbm_bytes_left = 0;
    u8 sbm_lane_cursor = 0;
    std::array<u8, 4> sbm_bytes{};

    // 4-word decoded queue (2 output ports) + 1-cycle decode output register
    std::deque<u32> dec_q;
    std::deque<u32> dec_pipe; // words decoded this cycle, visible in dec_q next cycle

    // Palette background write pipeline (2 phases, 2 bytes/cycle)
    bool pal_wr_busy = false;
    u8 pal_wr_base = 0;
    u8 pal_wr_phase = 0;
    std::array<i8, 4> pal_wr_vals{};
    u16 pal_busy_mask = 0;

    void reset_stream(u32 wt_addr, u32 total_vecs) {
        seg_valid.fill(false);
        seg_head = 0;
        seg_count = 0;
        for (auto& r : refill) r = RefillSlot{};
        next_fetch_addr = wt_addr;
        next_fetch_seq = 0;
        next_commit_seq = 0;
        bit_pos = 0;
        align_done = false;
        rem_vecs = total_vecs;
        zrun_rem = 0;
        sbm_active = 0;
        sbm_mask = 0;
        sbm_word = 0;
        sbm_bytes_left = 0;
        sbm_lane_cursor = 0;
        dec_q.clear();
        dec_pipe.clear();
        pal_wr_busy = false;
        pal_wr_phase = 0;
        pal_busy_mask = 0;
    }
};

// MAC pipeline beat
struct MacBeat {
    bool valid = false;
    bool is_zero_pixel_end = false; // all-zero pixel completion traveling pipeline
    bool has_nonzero = false;       // beat actually performed MAC
    bool is_first_nz = false;
    bool is_last_tap = false;
    bool is_second_partial = false;
    bool is_direct = false;
    u8 lanes_used = 0;              // 0, 1, or 2
    u32 p = 0;
    u32 dest_addr = 0;
    u8 k = 0;
    u8 ch_grp = 0;
    u8 post = 0;
    i32 partial_sum = 0;
};

// ACC skid entry (2-entry per tile)
struct AccSkidEntry {
    bool is_all_zero = false;
    bool is_first_nz = false;
    bool is_last_tap = false;
    u32 p = 0;
    u32 dest_addr = 0;
    u8 k = 0;
    u8 ch_grp = 0;
    u8 post = 0;
    i32 sum = 0;
};

struct TileEngine {
    u8 id = 0;
    std::deque<TileDesc> fifo;
    bool desc_active = false;
    bool desc_offered = false;
    TileDesc cur{};

    // Startup / loop buffer lookup
    u8 setup_stage = 0; // 0=idle, 1=lb_check, 2=running, 3=draining
    bool lb_hit = false;
    int lb_hit_slot = -1;
    bool lb_capturing = false;
    u8 lb_cap_count = 0;
    bool lb_cap_saw_reload = false;
    std::array<u32, 8> lb_cap_words{};
    std::array<LoopSlot, 4> loop_buf{};
    u32 lb_lru_clock = 0;

    // Persistent palette & epoch
    std::array<i8, 16> palette = RESET_PALETTE;
    u8 epoch = 0;

    // Loop buffer capture commit stall (1 cycle after pixel 0 finishes capture before pixel 1 scans)
    bool lb_commit_stall = false;
    // Shared read port round-robin pointer (0=idx, 1=wt/comp, 2=act; starts at 2=act at reset, persists)
    u8 rd_rr = 2;
    // Ready/valid hold latch on tile shared read port (must hold payload until accepted!)
    bool rd_hold_valid = false;
    u32 rd_hold_line = 0;
    u8 rd_hold_kind = REQ_NONE;
    u8 rd_hold_slot = 0;
    bool rd_hold_bypass = false;
    bool rd_hold_gather = false;

    // STRIDED act ROB (4 entries)
    std::array<LineRobEntry, 4> act_rob{};
    u8 act_rob_head = 0;
    u8 act_rob_count = 0;
    u32 act_fetch_row = 0;
    u32 act_fetch_line_in_row = 0;
    u32 act_fetch_row_end_line = 0;
    bool act_fetch_done = false;
    u32 act_cur_line_addr = 0;
    bool act_has_cur_line = false;

    // DENSE wt ROB (2 entries)
    std::array<LineRobEntry, 2> wt_rob{};
    u8 wt_rob_head = 0;
    u8 wt_rob_count = 0;
    u32 wt_fetch_idx = 0;   // next word index to fetch (in 8-word line steps)
    u32 wt_total_lines = 0;
    bool wt_fetch_done = false;
    // For DENSE reuse with k > 8: repeat line 1 for each pixel's taps 8..k-1
    u32 wt_reuse_px_fetched = 0;

    // GATHER state
    std::array<LineRobEntry, 2> idx_rob{};
    u8 idx_rob_head = 0;
    u8 idx_rob_count = 0;
    u32 idx_fetch_line = 0;
    u32 idx_total_lines = 0;
    u32 idx_inspect_j = 0;
    std::array<CoalSlot, 4> coal{};
    u32 coal_seq_gen = 0;
    std::deque<AsmEntry> asm_fifo;
    // Assembled activation words ready for scanner (2-tap wide assembly -> scanner)
    struct AsmWord {
        u32 word = 0;
    };
    std::deque<AsmWord> assembled_act;

    // COMP state
    CompState comp;

    // Scanner & tap cursor
    u32 cur_r = 0;
    u32 cur_c = 0;
    u32 cur_t = 0;
    u32 skip_run = 0;
    bool pixel_had_nz = false;
    bool scan_done = false;

    // Partial beat state for 3-4 active lanes
    bool second_beat_pend = false;
    MacBeat second_beat{};

    // 2-stage MAC pipeline + partial accumulator for combining 2 beats of 1 tap
    MacBeat mac_s1{};
    MacBeat mac_s2{};
    i32 tap_comb_sum = 0;
    bool tap_comb_first_nz = false;

    // Private DIRECT accumulator & DIRECT write stage
    u32 direct_acc = 0;
    bool dir_wr_valid = false;
    u32 dir_wr_addr = 0;
    u32 dir_wr_val = 0;
    u8 dir_wr_k = 0;

    // Arithmetic array retention / sleep
    u32 array_inact = 0;
    bool array_sleeping = false;
    u8 array_wake_timer = 0;

    // 2-entry ACC skid buffer
    std::deque<AccSkidEntry> acc_skid;
    u32 acc_upstream_cnt = 0;
    u32 acc_commit_cnt = 0;

    // Waiting for ACC drain before switching to DIRECT
    bool wait_acc_drain = false;

    // Retirement & CRC
    u32 retired_ops = 0;
    u32 crc_state = 0xffffffffu;
    bool crc_any = false;
    u32 last_ckpt_cycle = 0;
    u32 ckpt_count = 0;
};

// Shared ACC SRAM (4 banks x 8 rows) + 24-entry completion FIFO + parity scrubber
struct AccBankState {
    std::array<u32, 8> words{};
    u8 dirty_mask = 0; // bit per row (0..7)
    u8 rr_ptr = 0;     // per-bank E0/E1 round-robin arbiter
};

struct AccStage2 {
    bool valid = false;
    u8 bank = 0;
    u8 row = 0;
    u32 val = 0;
    bool is_last = false;
    u8 eng = 0;
    u32 p = 0;
    u32 dest = 0;
    u8 k = 0;
    u8 ch_grp = 0;
    u8 post = 0;
};

struct AccCompEntry {
    u8 eng = 0;
    u32 p = 0;
    u32 dest_addr = 0;
    bool is_zero = false;
    u8 k = 0;
    u8 ch_grp = 0;
    u8 post = 0;
    u32 acc_val = 0;
};

struct ChainBuf {
    bool active = false;
    u32 line_addr = 0;
    u8 ch_grp = 0;
    u8 post = 0;
    u8 count = 0;
    u32 age = 0;
    struct Item {
        u8 word_pos = 0;
        u8 k = 0;
        u32 acc_val = 0;
        u32 p = 0;
        bool is_zero = false;
    };
    std::array<Item, 4> items{};
};

struct WriteSkidEntry {
    u32 line_addr = 0;
    u8 word_mask = 0;
    std::array<u32, 8> words{};
    u8 eng = 0;
};

// DMA Engine
struct DmaEngine {
    std::deque<DmaDesc> fifo;
    bool desc_active = false;
    DmaDesc cur{};
    u16 rd_row = 0;
    u16 rd_col = 0;
    u16 wr_row = 0;
    u16 wr_col = 0;
    struct StageLine {
        bool valid = false;
        bool ready = false;
        u32 dst_addr = 0;
        std::array<u8, 32> data{};
    };
    std::array<StageLine, 8> stage{}; // 8-line ring buffer
    u8 stage_head = 0;
    u8 stage_count = 0;
    u32 retired_words = 0;
    u32 crc_state = 0xffffffffu;
    bool crc_any = false;
    u32 last_ckpt_cycle = 0;
    u32 ckpt_count = 0;
};

// Backing SRAM (56 KiB, single port, 6 cycles)
struct BackingSram {
    bool busy = false;
    u8 timer = 0;
    bool is_write = false;
    u32 line_addr = 0;
    u8 eng = 0;
    u8 kind = REQ_NONE;
    u8 slot = 0;
    u8 cache_bank = 0;
    bool to_cache = false;
    WriteSkidEntry wr_entry{};
    u8 rr_ptr = 0;
};

// External Memory (4 banks, 8-entry TX queue, 64-bit data bus)
struct ExtBank {
    bool open_valid = false;
    u16 open_page = 0;
    u8 busy_timer = 0;
    u8 page_hit_cnt = 0;
    u32 inact = 0;
    bool sleeping = false;
    u8 wake_timer = 0;
};

struct ExtTx {
    bool valid = false;
    bool is_write = false;
    u32 line_addr = 0;
    u8 eng = 0;
    u8 kind = REQ_NONE;
    u8 slot = 0;
    u8 cache_bank = 0;
    bool to_cache = false;
    u32 age = 0;
    u8 split_tag = 0;
    WriteSkidEntry wr_entry{};
};

struct SimCore {
    std::vector<u8> mem;
    u32 max_cycles = CYCLE_CAP;

    // Result state
    u32 status = 0;       // bit 0 done, bit 1 timeout
    u32 total_cycles = 0;
    std::vector<CkptRecord> ckpts;

    // Backing SRAM 1-cycle return pipeline (6-cycle service + 1-cycle return = 7-cycle latency, 6-cycle throughput)
    bool backing_resp_valid = false;
    bool backing_wr_drain = false;
    MemResp backing_resp{};
    // Local store 2-cycle read response pipeline (in-flight responses arriving next cycle)
    std::vector<MemResp> local_rd_pipe;

    // Subsystems
    std::array<TileEngine, 2> tiles{};
    DmaEngine dma{};
    std::array<LocalBank, 2> local_banks{};

    // Read-only cache: 64 sets x 4 ways
    std::array<std::array<CacheWay, 4>, 64> cache_sets{};
    std::array<CacheBank, 2> cache_banks{};

    // Backing SRAM
    BackingSram backing{};

    // Shared ACC + Scrubber + Chaining + Vector Unit
    std::array<AccBankState, 4> acc_banks{};
    std::array<AccStage2, 2> acc_s2{};
    u32 pending_drain_mask = 0;
    std::deque<AccCompEntry> acc_fifo;
    bool urgency = false;
    u8 acc_admit_phase = 0;
    u8 acc_comp_rr = 0;
    // Parity scrubber
    u8 scrub_cursor = 0; // 0..31: bank = cursor & 3, row = cursor >> 2
    u32 scrub_interval_cnt = 0;
    u8 scrub_defer_cnt = 0;
    u8 scrub_busy_timer = 0;
    u8 scrub_busy_bank = 0;
    u8 scrub_busy_row = 0;
    bool scrub_busy_dirty = false;
    bool scrub_preempt = false;
    bool scrub_pending = false;

    std::array<ChainBuf, 2> chain{};
    // Shared 4-lane vector unit
    bool vec_busy = false;
    u8 vec_timer = 0;
    u8 vec_eng = 0;
    ChainBuf vec_buf{};
    u8 vec_rr = 0;
    std::deque<WriteSkidEntry> wr_skid; // 2 entries

    // External Memory
    std::array<ExtBank, 4> ext_banks{};
    std::array<ExtTx, 8> ext_q{};
    u8 ext_bus_timer = 0;
    bool ext_bus_is_write = false;
    u8 ext_turnaround_timer = 0;
    bool ext_wr_drain = false;
    u8 ext_rd_rr = 0;
    u8 ext_wr_rr = 0;

    // Shared Activity Accumulator & Throttle
    u32 activity = 0;
    u8 throttle_tier = 0;
    u8 throttle_phase = 0;

    // Current cycle counter (1-based during tick)
    u32 cur_cycle = 0;

    SimCore();
    void reset();
    void write_mem(u32 addr, const u8* data, u32 len);
    void push_tile_desc(u8 eng, const u8* data);
    void push_dma_desc(const u8* data);
    void run_until_done();

    u32 read_word(u32 addr) const;
    void write_word(u32 addr, u32 val);
    void read_line(u32 line_addr, std::array<u8, 32>& out) const;
    void write_line_masked(u32 line_addr, u8 word_mask, const std::array<u32, 8>& words);

private:
    void tick();
    bool is_quiescent() const;
    void retire_tile_pixel(u8 eng, u32 val, u8 k);
    void retire_dma_line(const std::array<u8, 32>& line);
    void record_ckpt(u8 eng, u32 count, u32 crc_val);
    void deliver_read_resp(const MemResp& resp);
};

} // namespace dvp
