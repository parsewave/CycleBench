#include "sim_core.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>

namespace {

inline uint32_t crc_byte(uint32_t state, uint8_t b) {
    state ^= b;
    for (int i = 0; i < 8; ++i) {
        state = (state >> 1) ^ ((state & 1u) ? 0xedb88320u : 0u);
    }
    return state;
}

inline void write_u32(std::vector<uint8_t>& mem, uint32_t addr, uint32_t v) {
    mem[addr] = uint8_t(v & 0xffu);
    mem[addr + 1] = uint8_t((v >> 8) & 0xffu);
    mem[addr + 2] = uint8_t((v >> 16) & 0xffu);
    mem[addr + 3] = uint8_t((v >> 24) & 0xffu);
}

inline uint32_t active_lane_mask(uint32_t a, uint32_t w) {
    uint32_t m = 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t ab = uint8_t((a >> (8 * i)) & 0xffu);
        uint8_t wb = uint8_t((w >> (8 * i)) & 0xffu);
        if (ab != 0 && wb != 0) m |= (1u << i);
    }
    return m;
}

inline int popcnt4(uint32_t m) {
    return __builtin_popcount(m & 0xfu);
}

inline int32_t mac_dot(uint32_t a, uint32_t w) {
    int32_t s = 0;
    for (int i = 0; i < 4; ++i) {
        int8_t ab = int8_t((a >> (8 * i)) & 0xffu);
        int8_t wb = int8_t((w >> (8 * i)) & 0xffu);
        s += int32_t(ab) * int32_t(wb);
    }
    return s;
}

inline uint32_t apply_post(uint32_t acc, uint8_t ch_grp, uint8_t post) {
    if (post == 0) return acc;
    int32_t s = int32_t(acc) + int32_t(ch_grp ^ 0x15u) - 32;
    if (s < 0) return 0u;
    int32_t q = s >> 2;
    if (post == 2 && q > 255) q = 255;
    return uint32_t(q);
}

struct LineData {
    std::array<uint8_t, 32> bytes{};
    uint32_t word(uint32_t idx) const {
        uint32_t off = (idx & 7u) * 4u;
        return uint32_t(bytes[off]) |
               (uint32_t(bytes[off + 1]) << 8) |
               (uint32_t(bytes[off + 2]) << 16) |
               (uint32_t(bytes[off + 3]) << 24);
    }
    uint16_t half(uint32_t idx) const {
        uint32_t off = (idx & 15u) * 2u;
        return uint16_t(bytes[off]) | (uint16_t(bytes[off + 1]) << 8);
    }
};

enum StreamId : uint8_t {
    STR_ACT = 0,
    STR_WT = 1,
    STR_IDX = 2,
    STR_COAL = 3,
    STR_COMP = 4,
};

struct LoopSlot {
    bool valid = false;
    uint32_t wt = 0;
    uint8_t k = 0;
    bool comp = false;
    uint8_t epoch = 0;
    uint64_t lru_seq = 0;
    std::array<uint32_t, 8> words{};
};

struct RobEntry {
    bool allocated = false;
    bool req_sent = false;
    bool ready = false;
    uint32_t line_addr = 0;
    LineData data{};
};

struct CoalSlot {
    bool allocated = false;
    bool req_sent = false;
    bool ready = false;
    uint32_t line_addr = 0;
    uint8_t ref_count = 0;
    LineData data{};
};

struct AsmEntry {
    bool zero = false;
    uint8_t coal_slot = 0;
    uint8_t word_sel = 0;
};

struct CompBufSlot {
    bool allocated = false;
    bool req_sent = false;
    bool ready = false;
    uint32_t line_addr = 0;
    LineData data{};
};

struct CompDecoder {
    bool active = false;
    uint32_t next_fetch_addr = 0;
    uint32_t end_addr = 0;
    uint32_t rem_vecs = 0;
    uint32_t fetched_lines = 0;

    std::array<LineData, 3> segs{};
    std::array<bool, 3> seg_valid{};
    uint8_t head_seg = 0;
    uint8_t tail_seg = 0;
    uint32_t bit_in_seg = 0;
    std::array<CompBufSlot, 2> refill{};
    uint8_t refill_head = 0;

    uint8_t zrun_rem = 0;
    bool in_sbm = false;
    uint8_t sbm_mask = 0;
    uint8_t sbm_bytes_rem = 0;
    uint8_t sbm_lane_pos = 0;
    uint32_t sbm_word = 0;

    std::deque<uint32_t> dec_q; // max 4

    std::array<int8_t, 16> palette{};
    uint8_t epoch = 0;
    std::array<uint32_t, 16> pal_busy_until{};

    bool saw_reload = false;

    void init_reset() {
        palette = {0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8};
        epoch = 0;
        clear_stream();
    }

    void clear_stream() {
        active = false;
        next_fetch_addr = 0;
        end_addr = 0;
        rem_vecs = 0;
        fetched_lines = 0;
        seg_valid = {false, false, false};
        head_seg = 0;
        tail_seg = 0;
        bit_in_seg = 0;
        for (auto& r : refill) r = CompBufSlot{};
        refill_head = 0;
        zrun_rem = 0;
        in_sbm = false;
        sbm_mask = 0;
        sbm_bytes_rem = 0;
        sbm_lane_pos = 0;
        sbm_word = 0;
        dec_q.clear();
        pal_busy_until.fill(0);
        saw_reload = false;
    }

    uint32_t avail_bits() const {
        uint32_t cnt = 0;
        for (int i = 0; i < 3; ++i) {
            if (seg_valid[(head_seg + i) % 3]) cnt += 256;
            else break;
        }
        return cnt ? (cnt - bit_in_seg) : 0;
    }

    uint32_t peek_bits(uint32_t n) const {
        uint32_t val = 0;
        uint8_t seg = head_seg;
        uint32_t b = bit_in_seg;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t bit = (segs[seg].bytes[b >> 3] >> (b & 7u)) & 1u;
            val |= (bit << i);
            b++;
            if (b == 256) {
                b = 0;
                seg = (seg + 1) % 3;
            }
        }
        return val;
    }

    void consume_bits(uint32_t n) {
        bit_in_seg += n;
        while (bit_in_seg >= 256) {
            bit_in_seg -= 256;
            seg_valid[head_seg] = false;
            head_seg = (head_seg + 1) % 3;
        }
    }
};

struct MacStageEntry {
    bool valid = false;
    uint32_t p = 0;
    int32_t prod = 0;
    bool is_first_nz = false;
    bool is_last_tap = false;
    bool pixel_all_zero = false;
    uint32_t active_lanes = 0;
};

struct DirectWriteReq {
    bool valid = false;
    uint32_t addr = 0;
    uint32_t data = 0;
    uint32_t k = 0;
    uint32_t p = 0;
};

struct DirectCommitPending {
    bool valid = false;
    uint32_t addr = 0;
    uint32_t data = 0;
    uint32_t k = 0;
};

struct AccSkidEntry {
    bool valid = false;
    uint32_t eng = 0;
    uint32_t p = 0;
    uint32_t slot = 0;
    int32_t prod = 0;
    bool is_first_nz = false;
    bool is_last_tap = false;
    uint32_t dest = 0;
    uint8_t ch_grp = 0;
    uint8_t post = 0;
    uint8_t k = 0;
};

struct FifoPixelEntry {
    uint32_t eng = 0;
    uint32_t p = 0;
    uint32_t val = 0;
    uint32_t dest = 0;
    uint8_t ch_grp = 0;
    uint8_t post = 0;
    uint8_t k = 0;
    bool zero = false;
};

struct ChainingBuf {
    bool valid = false;
    uint32_t line_addr = 0;
    uint8_t ch_grp = 0;
    uint8_t post = 0;
    uint8_t count = 0;
    uint32_t age = 0;
    std::array<uint32_t, 4> vals{};
    std::array<uint8_t, 4> word_pos{};
    std::array<uint8_t, 4> k_arr{};
    std::array<uint32_t, 4> p_arr{};
};

struct WriteSkidEntry {
    bool valid = false;
    bool is_ext = false;
    uint32_t line_addr = 0;
    uint8_t word_mask = 0;
    std::array<uint32_t, 8> words{};
};

struct CacheWay {
    bool valid = false;
    uint32_t tag = 0;
    uint8_t rrpv = 3;
    uint8_t owner = 0;
    bool shared = false;
    LineData data{};
};

struct CacheMissCtrl {
    bool active = false;
    uint32_t addr = 0;
    uint8_t eng = 0;
    bool is_gather = false;
    uint8_t stream = 0;
    uint8_t slot = 0;
    uint32_t done_cycle = 0;
    bool wait_back = false;
    bool sent_to_ext = false;
    bool wait_ext_resp = false;
    LineData ext_data{};
};

struct EngineState {
    bool desc_active = false;
    bool prev_was_acc = false;
    bool wait_acc_drain = false;
    TileDesc desc{};

    // Loop buffer
    std::array<LoopSlot, 4> loop_buf{};
    uint64_t loop_seq = 0;
    bool loop_hit = false;
    int loop_slot_idx = -1;
    uint8_t loop_cap_cnt = 0;
    std::array<uint32_t, 8> loop_cap_words{};
    uint8_t startup_stall = 0;

    // ROBs
    std::array<RobEntry, 4> act_rob{};
    uint8_t act_head = 0;
    uint8_t act_tail = 0;
    uint8_t act_cnt = 0;

    std::array<RobEntry, 2> wt_rob{};
    uint8_t wt_head = 0;
    uint8_t wt_tail = 0;
    uint8_t wt_cnt = 0;

    std::array<RobEntry, 2> idx_rob{};
    uint8_t idx_head = 0;
    uint8_t idx_tail = 0;
    uint8_t idx_cnt = 0;

    // Gather
    std::array<CoalSlot, 4> coal{};
    std::deque<AsmEntry> asm_fifo; // max 16

    // Comp
    CompDecoder comp{};

    // Fetcher cursors
    uint32_t act_fetch_r = 0, act_fetch_c = 0, act_fetch_t = 0;
    uint32_t act_last_line = 0xffffffffu;
    uint32_t wt_fetch_j = 0;
    uint32_t wt_last_line = 0xffffffffu;
    uint32_t idx_fetch_j = 0;
    uint32_t idx_last_line = 0xffffffffu;

    // Consume cursors
    uint32_t act_cons_r = 0, act_cons_c = 0, act_cons_t = 0;
    uint32_t wt_cons_j = 0;
    uint32_t idx_insp_j = 0;
    uint32_t scan_r = 0, scan_c = 0, scan_t = 0;

    // Arithmetic / MAC
    uint8_t beat_rem = 0;
    uint32_t beat_a = 0, beat_w = 0, beat_p = 0;
    bool beat_first_nz = false;
    bool beat_last_tap = false;
    uint32_t beat_lanes = 0;
    bool cur_pix_had_nz = false;
    uint32_t direct_acc = 0;
    std::array<MacStageEntry, 2> mac_pipe{};
    DirectWriteReq direct_wr{};
    DirectCommitPending direct_commit{};

    // Sleep state
    uint32_t arith_idle = 0;
    bool arith_sleeping = false;
    uint8_t arith_wake_rem = 0;
    bool arith_waking = false;
    bool just_drained = false;

    uint32_t pixels_done = 0;
    uint32_t pending_acc_commits = 0;
    uint8_t read_rr = 0;

    // ACC slot tracking per engine (16 slots)
    std::array<bool, 16> slot_has_nz{};
    std::array<bool, 16> slot_done_pending_fifo{};
    std::array<uint32_t, 16> slot_dest{};
    std::array<uint8_t, 16> slot_grp{};
    std::array<uint8_t, 16> slot_post{};
    std::array<uint32_t, 16> slot_p{};

    void reset() {
        desc_active = false;
        prev_was_acc = false;
        wait_acc_drain = false;
        loop_buf.fill(LoopSlot{});
        loop_seq = 0;
        comp.init_reset();
        arith_idle = 0;
        arith_sleeping = false;
        arith_wake_rem = 0;
        arith_waking = false;
        pending_acc_commits = 0;
        read_rr = 0;
        slot_has_nz.fill(false);
        slot_done_pending_fifo.fill(false);
        clear_stream();
    }

    void clear_stream() {
        act_rob.fill(RobEntry{});
        act_head = act_tail = act_cnt = 0;
        wt_rob.fill(RobEntry{});
        wt_head = wt_tail = wt_cnt = 0;
        idx_rob.fill(RobEntry{});
        idx_head = idx_tail = idx_cnt = 0;
        coal.fill(CoalSlot{});
        asm_fifo.clear();
        comp.clear_stream();
        act_fetch_r = act_fetch_c = act_fetch_t = 0;
        act_last_line = 0xffffffffu;
        wt_fetch_j = 0;
        wt_last_line = 0xffffffffu;
        idx_fetch_j = 0;
        idx_last_line = 0xffffffffu;
        act_cons_r = act_cons_c = act_cons_t = 0;
        wt_cons_j = 0;
        idx_insp_j = 0;
        scan_r = scan_c = scan_t = 0;
        beat_rem = 0;
        cur_pix_had_nz = false;
        direct_acc = 0;
        mac_pipe.fill(MacStageEntry{});
        direct_wr = DirectWriteReq{};
        direct_commit = DirectCommitPending{};
        pixels_done = 0;
        loop_hit = false;
        loop_slot_idx = -1;
        loop_cap_cnt = 0;
        startup_stall = 0;
    }
};

} // namespace

SimModel::SimModel() : mem(MEM_SIZE, 0) {
    reset();
}

void SimModel::reset() {
    std::fill(mem.begin(), mem.end(), 0);
    tile_fifo[0].clear();
    tile_fifo[1].clear();
    dma_fifo.clear();
    status = 0;
    total_cycles = 0;
    ops_retired[0] = ops_retired[1] = ops_retired[2] = 0;
    crc_state[0] = crc_state[1] = crc_state[2] = 0xffffffffu;
    last_ckpt_cycle[0] = last_ckpt_cycle[1] = last_ckpt_cycle[2] = 0;
    ckpts.clear();
}

void SimModel::push_tile(uint32_t eng, const uint32_t words[8]) {
    if (eng > 1) return;
    TileDesc d;
    d.act = words[0];
    d.wt = words[1];
    d.idx = words[2];
    d.out = words[3];
    d.h = uint8_t((words[4] >> 24) & 0xffu);
    d.w = uint8_t((words[4] >> 16) & 0xffu);
    d.k = uint8_t((words[4] >> 8) & 0xffu);
    d.ch_grp = uint8_t(words[4] & 0xffu);
    d.act_row_stride_w = uint16_t(words[5] & 0xffffu);
    d.out_stride_w = uint16_t((words[5] >> 16) & 0xffffu);
    uint32_t flags = words[6];
    d.comp = (flags & 1u) != 0;
    d.gather = (flags & 2u) != 0;
    d.wt_reuse = (flags & 4u) != 0;
    d.bypass = (flags & 8u) != 0;
    d.direct = (flags & 16u) != 0;
    d.post = uint8_t((flags >> 5) & 3u);
    tile_fifo[eng].push_back(d);
}

void SimModel::push_dma(const uint32_t words[5]) {
    DmaDesc d;
    d.src = words[0];
    d.dst = words[1];
    d.lines_per_row = uint16_t(words[2] & 0xffffu);
    d.rows = uint16_t((words[2] >> 16) & 0xffffu);
    d.src_row_stride_lines = uint16_t(words[3] & 0xffffu);
    d.dst_row_stride_lines = uint16_t((words[3] >> 16) & 0xffffu);
    dma_fifo.push_back(d);
}

void SimModel::run() {
    ckpts.clear();
    ops_retired[0] = ops_retired[1] = ops_retired[2] = 0;
    crc_state[0] = crc_state[1] = crc_state[2] = 0xffffffffu;
    last_ckpt_cycle[0] = last_ckpt_cycle[1] = last_ckpt_cycle[2] = 0;
    status = 0;
    total_cycles = 0;

    std::array<EngineState, 2> engs{};
    engs[0].reset();
    engs[1].reset();
    std::array<uint8_t, 2> local_bank_rr{0, 0};

    size_t tile_idx[2] = {0, 0};
    size_t dma_idx = 0;

    std::array<std::array<CacheWay, 4>, 64> cache{};
    std::array<CacheMissCtrl, 2> cache_miss{};

    struct PendingDelivery {
        uint32_t ready_cycle = 0;
        uint8_t eng = 0;
        uint8_t stream = 0;
        uint8_t slot = 0;
        uint32_t addr = 0;
        LineData data{};
    };
    std::vector<PendingDelivery> deliveries;

    uint32_t backing_busy_until = 0;

    struct ExtBank {
        int32_t open_page = -1;
        uint32_t page_hits = 0;
        uint32_t busy_until = 0;
        uint32_t idle_cycles = 0;
        bool sleeping = false;
        bool waking = false;
        uint8_t wake_rem = 0;
    };
    std::array<ExtBank, 4> ext_banks{};

    // DMA
    bool dma_active = false;
    DmaDesc dma_cur{};
    uint16_t dma_r_row = 0, dma_r_line = 0;
    uint16_t dma_w_row = 0, dma_w_line = 0;
    struct DmaLineSlot {
        bool ready = false;
        uint32_t src_addr = 0;
        uint32_t dst_addr = 0;
        LineData data{};
    };
    std::deque<DmaLineSlot> dma_stage; // max 8
    uint32_t dma_read_inflight = 0;

    struct ExtTx {
        uint32_t id = 0;
        bool is_write = false;
        uint8_t kind = 0; // 0=tile_bypass, 1=cache_miss, 2=acc_write, 3=dma_read, 4=dma_write
        uint8_t eng = 0;
        uint8_t stream = 0;
        uint8_t slot = 0;
        uint32_t base_addr = 0;
        uint8_t len = 1;
        uint8_t issued = 0;
        uint8_t returned = 0;
        uint8_t split_rem = 0;
        uint32_t age = 0;
        uint8_t word_mask = 0xff;
        std::array<LineData, 4> wdata{};
    };
    std::deque<ExtTx> ext_q; // max 8
    uint32_t next_tx_id = 1;

    struct ExtSub {
        uint32_t tx_id = 0;
        uint8_t seq_in_tx = 0;
        bool is_write = false;
        uint8_t kind = 0;
        uint8_t eng = 0;
        uint8_t stream = 0;
        uint8_t slot = 0;
        uint32_t addr = 0;
        uint8_t bank = 0;
        uint32_t page = 0;
        uint8_t word_mask = 0xff;
        LineData wdata{};
        bool bank_started = false;
        uint32_t bank_ready_cycle = 0;
        bool bus_started = false;
        uint32_t bus_done_cycle = 0;
    };
    std::vector<ExtSub> ext_subs; // max 8
    uint32_t ext_bus_busy_until = 0;
    int ext_bus_dir = -1; // -1, 0=read, 1=write
    uint32_t ext_turnaround_until = 0;

    // ACC
    std::array<std::deque<AccSkidEntry>, 2> acc_skid; // max 2
    std::array<uint32_t, 32> acc_sram{};
    std::array<bool, 32> acc_dirty{};
    uint32_t acc_pending_mask = 0;
    std::array<uint32_t, 4> acc_bank_busy_until{};
    std::deque<FifoPixelEntry> acc_fifo; // max 24
    bool urgency = false;
    std::array<ChainingBuf, 2> chain_buf{};
    std::deque<WriteSkidEntry> write_skid; // max 2

    // Scrubber
    uint32_t scrub_timer = 0;
    uint8_t scrub_cursor = 0;

    // Activity accumulator
    uint32_t act_accum = 0;
    uint8_t throttle_tier = 0;
    uint32_t throttle_phase = 0;

    auto load_line = [&](uint32_t addr) -> LineData {
        LineData ld;
        uint32_t base = addr & ~31u;
        std::memcpy(ld.bytes.data(), &mem[base], 32);
        return ld;
    };

    auto retire_tile_pixel = [&](uint32_t e, uint32_t k_ops, uint32_t out_word, uint32_t clk) {
        uint32_t old_ops = ops_retired[e];
        uint32_t new_ops = old_ops + k_ops;
        ops_retired[e] = new_ops;
        for (int b = 0; b < 4; ++b) {
            crc_state[e] = crc_byte(crc_state[e], uint8_t((out_word >> (8 * b)) & 0xffu));
        }
        if (old_ops / 128 < new_ops / 128) {
            uint32_t idx = new_ops / 128;
            ckpts.push_back({e, idx, clk - last_ckpt_cycle[e], crc_state[e] ^ 0xffffffffu});
            last_ckpt_cycle[e] = clk;
        }
    };

    auto retire_dma_line = [&](uint32_t dst_addr, const LineData& ld, uint32_t clk) {
        for (int i = 0; i < 32; ++i) {
            mem[dst_addr + i] = ld.bytes[i];
            crc_state[2] = crc_byte(crc_state[2], ld.bytes[i]);
        }
        uint32_t old_w = ops_retired[2];
        uint32_t new_w = old_w + 8;
        ops_retired[2] = new_w;
        if (old_w / 128 < new_w / 128) {
            uint32_t idx = new_w / 128;
            ckpts.push_back({2, idx, clk - last_ckpt_cycle[2], crc_state[2] ^ 0xffffffffu});
            last_ckpt_cycle[2] = clk;
        }
    };

    auto deliver_to_slot = [&](uint8_t e, uint8_t stream, uint8_t slot, const LineData& ld) {
        auto& es = engs[e];
        if (!es.desc_active) return;
        if (stream == STR_ACT) {
            es.act_rob[slot].data = ld;
            es.act_rob[slot].ready = true;
        } else if (stream == STR_WT) {
            es.wt_rob[slot].data = ld;
            es.wt_rob[slot].ready = true;
        } else if (stream == STR_IDX) {
            es.idx_rob[slot].data = ld;
            es.idx_rob[slot].ready = true;
        } else if (stream == STR_COAL) {
            es.coal[slot].data = ld;
            es.coal[slot].ready = true;
        } else if (stream == STR_COMP) {
            es.comp.refill[slot].data = ld;
            es.comp.refill[slot].ready = true;
        }
    };

    auto advance_comp_refill = [&](EngineState& es) {
        auto& cp = es.comp;
        while (cp.refill[cp.refill_head].allocated && cp.refill[cp.refill_head].ready) {
            // Find free segment
            int free_cnt = 0;
            for (int i = 0; i < 3; ++i) if (!cp.seg_valid[i]) free_cnt++;
            if (free_cnt == 0) break;
            cp.segs[cp.tail_seg] = cp.refill[cp.refill_head].data;
            cp.seg_valid[cp.tail_seg] = true;
            cp.tail_seg = (cp.tail_seg + 1) % 3;
            cp.refill[cp.refill_head] = CompBufSlot{};
            cp.refill_head = (cp.refill_head + 1) & 1u;
        }
    };

    auto local_bank_arbitrate_and_run = [&](uint32_t clk, uint8_t bank,
                                            bool& e0_rd_ok, bool& e1_rd_ok,
                                            bool& e0_wr_ok, bool& e1_wr_ok,
                                            bool& dma_wr_ok,
                                            bool e0_rd_want, uint32_t e0_rd_addr,
                                            bool e1_rd_want, uint32_t e1_rd_addr,
                                            bool e0_wr_want, uint32_t e0_wr_addr,
                                            bool e1_wr_want, uint32_t e1_wr_addr,
                                            bool dma_wr_want, uint32_t dma_wr_addr) {
        (void)clk;
        e0_rd_ok = e1_rd_ok = e0_wr_ok = e1_wr_ok = dma_wr_ok = false;
        // Priority: reads before writes; eng 0 before eng 1; direct before dma
        if (e0_rd_want && ((e0_rd_addr >> 5) & 1u) == bank) {
            e0_rd_ok = true;
        } else if (e1_rd_want && ((e1_rd_addr >> 5) & 1u) == bank) {
            e1_rd_ok = true;
        } else if (e0_wr_want && ((e0_wr_addr >> 5) & 1u) == bank) {
            e0_wr_ok = true;
        } else if (e1_wr_want && ((e1_wr_addr >> 5) & 1u) == bank) {
            e1_wr_ok = true;
        } else if (dma_wr_want && ((dma_wr_addr >> 5) & 1u) == bank) {
            dma_wr_ok = true;
        }
    };
    (void)local_bank_arbitrate_and_run;

    // Helper: check if tile descriptor is complete and drained
    auto tile_all_taps_consumed = [&](const EngineState& es) -> bool {
        return es.scan_r >= es.desc.h;
    };

    uint32_t clk = 0;
    for (clk = 1; clk <= max_cycles; ++clk) {
        // Check quiescence BEFORE executing cycle clk
        bool any_work = false;
        for (int e = 0; e < 2; ++e) {
            if (tile_idx[e] < tile_fifo[e].size() || engs[e].desc_active ||
                engs[e].pending_acc_commits > 0 || engs[e].direct_commit.valid) {
                any_work = true;
            }
            if (!acc_skid[e].empty() || chain_buf[e].valid) any_work = true;
        }
        if (dma_idx < dma_fifo.size() || dma_active || !dma_stage.empty() || dma_read_inflight > 0) {
            any_work = true;
        }
        if (!acc_fifo.empty() || !write_skid.empty() || !ext_q.empty() || !ext_subs.empty() || !deliveries.empty()) {
            any_work = true;
        }
        if (backing_busy_until >= clk || ext_bus_busy_until >= clk || ext_turnaround_until >= clk) any_work = true;
        for (int b = 0; b < 4; ++b) {
            if (ext_banks[b].busy_until >= clk) any_work = true;
        }
        for (int b = 0; b < 2; ++b) {
            if (cache_miss[b].active) any_work = true;
        }
        if (!any_work) {
            total_cycles = clk - 1;
            status = 1;
            return;
        }

        // 0. Throttle enables for this cycle
        bool mac_en = true;
        bool vec_en = true;
        if (throttle_tier == 1) {
            mac_en = (throttle_phase & 3u) != 3u;
            vec_en = mac_en;
            throttle_phase = (throttle_phase + 1) & 3u;
        } else if (throttle_tier == 2) {
            mac_en = (throttle_phase & 1u) == 0u;
            vec_en = mac_en;
            throttle_phase = (throttle_phase + 1) & 1u;
        } else {
            throttle_phase = 0;
        }

        // 1. Tick sleep timers / wake sequencers
        for (int b = 0; b < 4; ++b) {
            auto& eb = ext_banks[b];
            if (eb.waking) {
                if (eb.wake_rem > 0) eb.wake_rem--;
                if (eb.wake_rem == 0) {
                    eb.waking = false;
                    eb.sleeping = false;
                    eb.open_page = -1;
                    eb.idle_cycles = 0;
                }
            }
        }
        for (int e = 0; e < 2; ++e) {
            auto& es = engs[e];
            if (es.arith_waking) {
                if (es.arith_wake_rem > 0) es.arith_wake_rem--;
                if (es.arith_wake_rem == 0) {
                    es.arith_waking = false;
                    es.arith_sleeping = false;
                    es.arith_idle = 0;
                }
            }
        }

        // 2. Deliver pending read responses ready at clk
        for (size_t i = 0; i < deliveries.size();) {
            if (deliveries[i].ready_cycle <= clk) {
                deliver_to_slot(deliveries[i].eng, deliveries[i].stream, deliveries[i].slot, deliveries[i].data);
                deliveries.erase(deliveries.begin() + i);
            } else {
                ++i;
            }
        }
        for (int b = 0; b < 2; ++b) {
            auto& cm = cache_miss[b];
            if (cm.active && cm.done_cycle <= clk) {
                // Install into cache
                uint32_t set = (cm.addr >> 5) & 63u;
                uint32_t tag = (cm.addr >> 11) & 0x1fffu;
                int victim = -1;
                for (int w = 0; w < 4; ++w) {
                    if (!cache[set][w].valid) { victim = w; break; }
                }
                while (victim < 0) {
                    for (int w = 0; w < 4; ++w) {
                        if (cache[set][w].rrpv == 3) { victim = w; break; }
                    }
                    if (victim < 0) {
                        for (int w = 0; w < 4; ++w) {
                            if (cache[set][w].rrpv < 3) cache[set][w].rrpv++;
                        }
                    }
                }
                LineData ld = load_line(cm.addr);
                cache[set][victim].valid = true;
                cache[set][victim].tag = tag;
                cache[set][victim].rrpv = cm.is_gather ? 3 : 2;
                cache[set][victim].owner = cm.eng;
                cache[set][victim].shared = false;
                cache[set][victim].data = ld;

                deliver_to_slot(cm.eng, cm.stream, cm.slot, ld);
                cm.active = false;
            }
        }
        for (int e = 0; e < 2; ++e) {
            if (engs[e].desc_active && engs[e].desc.comp) {
                advance_comp_refill(engs[e]);
            }
        }

        // 3. External memory bus & sub-request completion
        // Check bus completion
        for (size_t i = 0; i < ext_subs.size();) {
            auto& sub = ext_subs[i];
            if (sub.bus_started && sub.bus_done_cycle <= clk) {
                if (!sub.is_write) {
                    if (sub.kind == 0) { // tile bypass
                        deliveries.push_back({clk, sub.eng, sub.stream, sub.slot, sub.addr, load_line(sub.addr)});
                    } else if (sub.kind == 1) { // cache miss
                        uint8_t cb = uint8_t((sub.addr >> 5) & 1u);
                        if (cache_miss[cb].active && cache_miss[cb].wait_ext_resp) {
                            cache_miss[cb].wait_ext_resp = false;
                            cache_miss[cb].done_cycle = clk + 2;
                        }
                    } else if (sub.kind == 3) { // dma read
                        for (auto& ds : dma_stage) {
                            if (!ds.ready && ds.src_addr == sub.addr) {
                                ds.data = load_line(sub.addr);
                                ds.ready = true;
                                dma_read_inflight--;
                                break;
                            }
                        }
                    }
                } else {
                    if (sub.kind == 2) { // acc write
                        for (int w = 0; w < 8; ++w) {
                            if ((sub.word_mask >> w) & 1u) {
                                write_u32(mem, sub.addr + 4 * w, sub.wdata.word(w));
                            }
                        }
                    }
                }
                // Update parent ExtTx
                for (size_t t = 0; t < ext_q.size(); ++t) {
                    if (ext_q[t].id == sub.tx_id) {
                        ext_q[t].returned++;
                        if (ext_q[t].returned >= ext_q[t].len) {
                            ext_q.erase(ext_q.begin() + t);
                        }
                        break;
                    }
                }
                ext_subs.erase(ext_subs.begin() + i);
            } else {
                ++i;
            }
        }

        // Split setup & issue sub-requests from ext_q into ext_subs
        for (auto& tx : ext_q) {
            tx.age++;
            if (tx.split_rem > 0) {
                tx.split_rem--;
                continue;
            }
            while (tx.issued < tx.len && ext_subs.size() < 8) {
                ExtSub sub;
                sub.tx_id = tx.id;
                sub.seq_in_tx = tx.issued;
                sub.is_write = tx.is_write;
                sub.kind = tx.kind;
                sub.eng = tx.eng;
                sub.stream = tx.stream;
                sub.slot = tx.slot;
                sub.addr = tx.base_addr + 32u * tx.issued;
                sub.bank = uint8_t((sub.addr >> 5) & 3u);
                sub.page = (sub.addr >> 14) & 0x3ffu;
                sub.word_mask = tx.word_mask;
                if (tx.is_write) sub.wdata = tx.wdata[tx.issued];
                ext_subs.push_back(sub);
                tx.issued++;
                // Only issue 1 line per cycle for split? Or all?
                // Wait: for DMA bursts, splitting across 128B boundary had +1 cycle
                break;
            }
        }

        // Start bank service for waiting ext_subs
        for (auto& sub : ext_subs) {
            if (!sub.bank_started) {
                auto& eb = ext_banks[sub.bank];
                if (eb.busy_until < clk && !eb.waking) {
                    if (eb.sleeping) {
                        eb.waking = true;
                        eb.wake_rem = 8; // 8-cycle wake
                    } else {
                        uint32_t pen = 0;
                        if (eb.open_page < 0) pen = 3;
                        else if (uint32_t(eb.open_page) != sub.page) pen = 6;
                        eb.open_page = int32_t(sub.page);
                        eb.idle_cycles = 0;
                        sub.bank_started = true;
                        sub.bank_ready_cycle = clk + pen + 1;
                        eb.busy_until = clk + pen + 3;
                    }
                }
            }
        }

        // Schedule 64-bit external data bus
        if (ext_bus_busy_until < clk && ext_turnaround_until < clk) {
            // Find ready ext_sub
            int pick = -1;
            int desired_dir = ext_bus_dir;
            // Check if any waiting sub matches current dir
            for (int pass = 0; pass < 2 && pick < 0; ++pass) {
                for (size_t i = 0; i < ext_subs.size(); ++i) {
                    auto& sub = ext_subs[i];
                    if (!sub.bank_started || sub.bus_started || sub.bank_ready_cycle > clk) continue;
                    int dir = sub.is_write ? 1 : 0;
                    if (pass == 0 && desired_dir != -1 && dir != desired_dir) continue;
                    // For DMA reads, enforce ordered reassembly within same tx
                    if (sub.kind == 3) {
                        bool earlier_unstarted = false;
                        for (size_t j = 0; j < ext_subs.size(); ++j) {
                            if (ext_subs[j].tx_id == sub.tx_id && ext_subs[j].seq_in_tx < sub.seq_in_tx) {
                                earlier_unstarted = true;
                                break;
                            }
                        }
                        if (earlier_unstarted) continue;
                    }
                    pick = int(i);
                    break;
                }
            }
            if (pick >= 0) {
                auto& sub = ext_subs[pick];
                int dir = sub.is_write ? 1 : 0;
                if (ext_bus_dir != -1 && ext_bus_dir != dir) {
                    ext_turnaround_until = clk; // 1 cycle turnaround
                    ext_bus_dir = dir;
                } else {
                    ext_bus_dir = dir;
                    sub.bus_started = true;
                    sub.bus_done_cycle = clk + 3; // 4 bus cycles (clk..clk+3)
                    ext_bus_busy_until = clk + 3;
                }
            }
        }

        // Update ext bank idle counters
        for (int b = 0; b < 4; ++b) {
            auto& eb = ext_banks[b];
            bool bank_active = (eb.busy_until >= clk) || eb.waking;
            for (const auto& sub : ext_subs) {
                if (sub.bank == b) bank_active = true;
            }
            if (!bank_active && !eb.sleeping) {
                eb.idle_cycles++;
                if (eb.idle_cycles >= 24) {
                    eb.sleeping = true;
                    eb.open_page = -1;
                }
            }
        }

        // 4. Write skid -> Backing or External
        if (!write_skid.empty()) {
            auto& ws = write_skid.front();
            if (!ws.is_ext) {
                if (backing_busy_until < clk) {
                    for (int w = 0; w < 8; ++w) {
                        if ((ws.word_mask >> w) & 1u) {
                            write_u32(mem, ws.line_addr + 4 * w, ws.words[w]);
                        }
                    }
                    backing_busy_until = clk + 5;
                    write_skid.pop_front();
                }
            } else {
                if (ext_q.size() < 8) {
                    ExtTx tx;
                    tx.id = next_tx_id++;
                    tx.is_write = true;
                    tx.kind = 2;
                    tx.base_addr = ws.line_addr;
                    tx.len = 1;
                    tx.word_mask = ws.word_mask;
                    for (int w = 0; w < 8; ++w) {
                        uint32_t v = ws.words[w];
                        tx.wdata[0].bytes[4 * w + 0] = uint8_t(v & 0xffu);
                        tx.wdata[0].bytes[4 * w + 1] = uint8_t((v >> 8) & 0xffu);
                        tx.wdata[0].bytes[4 * w + 2] = uint8_t((v >> 16) & 0xffu);
                        tx.wdata[0].bytes[4 * w + 3] = uint8_t((v >> 24) & 0xffu);
                    }
                    ext_q.push_back(tx);
                    write_skid.pop_front();
                }
            }
        }

        // 5. Cache miss controllers -> Backing / Ext
        for (int b = 0; b < 2; ++b) {
            auto& cm = cache_miss[b];
            if (!cm.active) continue;
            if (cm.wait_back) {
                if (backing_busy_until < clk) {
                    backing_busy_until = clk + 5;
                    cm.wait_back = false;
                    cm.done_cycle = clk + 6;
                }
            } else if (!cm.sent_to_ext) {
                if (ext_q.size() < 8) {
                    ExtTx tx;
                    tx.id = next_tx_id++;
                    tx.is_write = false;
                    tx.kind = 1;
                    tx.eng = cm.eng;
                    tx.stream = cm.stream;
                    tx.slot = cm.slot;
                    tx.base_addr = cm.addr & ~31u;
                    tx.len = 1;
                    ext_q.push_back(tx);
                    cm.sent_to_ext = true;
                    cm.wait_ext_resp = true;
                }
            }
        }

        // 6. Chaining buffers -> 4-lane arithmetic unit -> write_skid
        uint32_t vec_active_lanes = 0;
        if (vec_en && write_skid.size() < 2) {
            for (int e = 0; e < 2; ++e) {
                auto& cb = chain_buf[e];
                if (!cb.valid) continue;
                bool ctx_change = !acc_fifo.empty() && acc_fifo.front().eng == uint32_t(e) &&
                                  ((acc_fifo.front().dest & ~31u) != cb.line_addr ||
                                   acc_fifo.front().ch_grp != cb.ch_grp ||
                                   acc_fifo.front().post != cb.post);
                bool drain_req = engs[e].desc_active && engs[e].desc.direct;
                bool tile_done_flush = !engs[e].desc_active && acc_fifo.empty() && acc_skid[e].empty();
                bool age_hit = cb.age >= 90;
                if (cb.count == 4 || ctx_change || urgency || drain_req || tile_done_flush || age_hit) {
                    WriteSkidEntry ws;
                    ws.valid = true;
                    ws.is_ext = cb.line_addr >= 0x010000u;
                    ws.line_addr = cb.line_addr;
                    for (uint8_t i = 0; i < cb.count; ++i) {
                        uint32_t out_w = apply_post(cb.vals[i], cb.ch_grp, cb.post);
                        ws.word_mask |= uint8_t(1u << cb.word_pos[i]);
                        ws.words[cb.word_pos[i]] = out_w;
                        retire_tile_pixel(uint32_t(e), cb.k_arr[i], out_w, clk);
                        engs[e].pending_acc_commits--;
                    }
                    vec_active_lanes += cb.count;
                    write_skid.push_back(ws);
                    cb = ChainingBuf{};
                    break;
                }
            }
        }
        for (int e = 0; e < 2; ++e) {
            if (chain_buf[e].valid) chain_buf[e].age++;
        }

        // Collect 1 pixel from acc_fifo into chaining buffer
        if (!acc_fifo.empty()) {
            const auto& fp = acc_fifo.front();
            auto& cb = chain_buf[fp.eng];
            uint32_t line = fp.dest & ~31u;
            uint8_t wpos = uint8_t((fp.dest >> 2) & 7u);
            if (!cb.valid) {
                cb.valid = true;
                cb.line_addr = line;
                cb.ch_grp = fp.ch_grp;
                cb.post = fp.post;
                cb.count = 1;
                cb.age = 0;
                cb.vals[0] = fp.val;
                cb.word_pos[0] = wpos;
                cb.k_arr[0] = fp.k;
                cb.p_arr[0] = fp.p;
                acc_fifo.pop_front();
            } else if (cb.count < 4 && cb.line_addr == line && cb.ch_grp == fp.ch_grp && cb.post == fp.post) {
                uint8_t idx = cb.count++;
                cb.vals[idx] = fp.val;
                cb.word_pos[idx] = wpos;
                cb.k_arr[idx] = fp.k;
                cb.p_arr[idx] = fp.p;
                acc_fifo.pop_front();
            }
        }

        // Urgency hysteresis
        if (acc_fifo.size() >= 16) urgency = true;
        else if (acc_fifo.size() <= 8) urgency = false;

        // 7. Accumulator SRAM banks + Scrubber + readout to acc_fifo
        scrub_timer++;
        bool scrub_due = (scrub_timer >= 512);
        for (uint8_t b = 0; b < 4; ++b) {
            if (acc_bank_busy_until[b] >= clk) continue;
            // Readout pending finished pixel for bank b
            bool did_bank = false;
            for (int e = 0; e < 2 && !did_bank; ++e) {
                for (uint8_t s = b; s < 16; s += 4) {
                    if (engs[e].slot_done_pending_fifo[s] && acc_fifo.size() < 24) {
                        uint32_t slot = uint32_t(e * 16 + s);
                        FifoPixelEntry fp;
                        fp.eng = uint32_t(e);
                        fp.p = engs[e].slot_p[s];
                        fp.val = acc_sram[slot];
                        fp.dest = engs[e].slot_dest[s];
                        fp.ch_grp = engs[e].slot_grp[s];
                        fp.post = engs[e].slot_post[s];
                        fp.k = engs[e].desc.k;
                        fp.zero = false;
                        acc_fifo.push_back(fp);
                        engs[e].slot_done_pending_fifo[s] = false;
                        engs[e].slot_has_nz[s] = false;
                        acc_pending_mask &= ~(1u << slot);
                        acc_dirty[slot] = false;
                        acc_bank_busy_until[b] = clk;
                        did_bank = true;
                        break;
                    }
                }
            }
            if (did_bank) continue;

            // Accept from acc_skid[0..1]
            for (int e = 0; e < 2 && !did_bank; ++e) {
                if (!acc_skid[e].empty() && (acc_skid[e].front().slot & 3u) == b) {
                    auto ak = acc_skid[e].front();
                    uint32_t slot = ak.slot;
                    uint8_t s_local = uint8_t(slot & 15u);
                    if (ak.is_first_nz) {
                        acc_sram[slot] = uint32_t(ak.prod);
                        acc_bank_busy_until[b] = clk; // 1 cycle
                    } else {
                        acc_sram[slot] += uint32_t(ak.prod);
                        acc_bank_busy_until[b] = clk + 1; // 2 cycles
                    }
                    acc_dirty[slot] = true;
                    if (ak.is_last_tap) {
                        engs[e].slot_done_pending_fifo[s_local] = true;
                        engs[e].slot_dest[s_local] = ak.dest;
                        engs[e].slot_grp[s_local] = ak.ch_grp;
                        engs[e].slot_post[s_local] = ak.post;
                        engs[e].slot_p[s_local] = ak.p;
                    }
                    acc_skid[e].pop_front();
                    did_bank = true;
                    break;
                }
            }
            if (!did_bank && scrub_due && (scrub_cursor & 3u) == b) {
                scrub_timer = 0;
                uint32_t slot = scrub_cursor;
                acc_bank_busy_until[b] = acc_dirty[slot] ? (clk + 1) : clk;
                scrub_cursor = (scrub_cursor + 1) & 31u;
            }
        }

        // 8. Local SRAM Bank Arbitration (Tile reads, Direct writes, DMA local writes)
        // Collect read requests from Tile 0 and Tile 1 first (to arbitrate read port per engine)
        struct LocalReadCandidate {
            bool valid = false;
            uint8_t stream = 0;
            uint8_t slot = 0;
            uint32_t addr = 0;
        };
        std::array<LocalReadCandidate, 2> tile_rd_req{};

        for (int e = 0; e < 2; ++e) {
            auto& es = engs[e];
            if (!es.desc_active || es.startup_stall > 0) continue;
            // Collect possible read stream requests on engine e's shared read port
            // Streams: ACT (strided or coal), WT (dense or comp refill), IDX (gather)
            std::vector<LocalReadCandidate> cands;
            // 1) ACT / COAL
            if (!es.desc.gather) {
                if (es.act_fetch_r < es.desc.h && es.act_cnt < 4) {
                    uint32_t waddr = es.desc.act + 4u * (es.act_fetch_r * es.desc.act_row_stride_w +
                                                         es.act_fetch_c * es.desc.k + es.act_fetch_t);
                    uint32_t laddr = waddr & ~31u;
                    if (laddr == es.act_last_line) {
                        // Already fetched in current ROB
                    } else {
                        cands.push_back({true, STR_ACT, es.act_tail, laddr});
                    }
                }
            } else {
                for (uint8_t s = 0; s < 4; ++s) {
                    if (es.coal[s].allocated && !es.coal[s].req_sent) {
                        cands.push_back({true, STR_COAL, s, es.coal[s].line_addr});
                        break;
                    }
                }
            }
            // 2) IDX
            if (es.desc.gather) {
                uint32_t total = uint32_t(es.desc.h) * es.desc.w * es.desc.k;
                if (es.idx_fetch_j < total && es.idx_cnt < 2) {
                    uint32_t laddr = (es.desc.idx + 2u * es.idx_fetch_j) & ~31u;
                    if (laddr != es.idx_last_line) {
                        cands.push_back({true, STR_IDX, es.idx_tail, laddr});
                    }
                }
            }
            // 3) WT / COMP
            if (!es.desc.comp) {
                bool need_wt = !es.desc.wt_reuse || (!es.loop_hit && es.wt_fetch_j < es.desc.k) ||
                               (es.desc.k > 8 && es.wt_fetch_j >= 8);
                uint32_t wt_total = es.desc.wt_reuse ? es.desc.k : uint32_t(es.desc.h) * es.desc.w * es.desc.k;
                if (need_wt && es.wt_fetch_j < wt_total && es.wt_cnt < 2) {
                    uint32_t laddr = (es.desc.wt + 4u * es.wt_fetch_j) & ~31u;
                    if (laddr != es.wt_last_line) {
                        cands.push_back({true, STR_WT, es.wt_tail, laddr});
                    }
                }
            } else {
                bool need_comp = !es.desc.wt_reuse || !es.loop_hit;
                if (need_comp && es.comp.active) {
                    int free_segs = 0;
                    for (int i = 0; i < 3; ++i) if (!es.comp.seg_valid[i]) free_segs++;
                    int inflight = 0;
                    for (int i = 0; i < 2; ++i) if (es.comp.refill[i].allocated) inflight++;
                    if (inflight < free_segs && es.comp.next_fetch_addr < es.comp.end_addr) {
                        for (int i = 0; i < 2; ++i) {
                            uint8_t sl = (es.comp.refill_head + i) & 1u;
                            if (!es.comp.refill[sl].allocated) {
                                cands.push_back({true, STR_COMP, sl, es.comp.next_fetch_addr});
                                break;
                            }
                        }
                    }
                }
            }

            if (!cands.empty()) {
                tile_rd_req[e] = cands[es.read_rr % cands.size()];
                es.read_rr++;
            }
        }

        // Arbitrate local SRAM banks (0 and 1)
        bool e0_rd_local = tile_rd_req[0].valid && tile_rd_req[0].addr < 0x2000u;
        bool e1_rd_local = tile_rd_req[1].valid && tile_rd_req[1].addr < 0x2000u;
        bool e0_wr_local = engs[0].direct_wr.valid;
        bool e1_wr_local = engs[1].direct_wr.valid;
        bool dma_wr_local = dma_active && !dma_stage.empty() && dma_stage.front().ready &&
                            dma_stage.front().dst_addr < 0x2000u;

        std::array<bool, 2> rd_accepted{false, false};
        std::array<bool, 2> direct_wr_accepted{false, false};
        bool dma_local_wr_accepted = false;

        for (uint8_t b = 0; b < 2; ++b) {
            bool r0 = e0_rd_local && ((tile_rd_req[0].addr >> 5) & 1u) == b;
            bool r1 = e1_rd_local && ((tile_rd_req[1].addr >> 5) & 1u) == b;
            bool w0 = e0_wr_local && ((engs[0].direct_wr.addr >> 5) & 1u) == b;
            bool w1 = e1_wr_local && ((engs[1].direct_wr.addr >> 5) & 1u) == b;
            bool dw = dma_wr_local && ((dma_stage.front().dst_addr >> 5) & 1u) == b;
            if (r0 && r1) {
                if (local_bank_rr[b] == 0) { rd_accepted[0] = true; local_bank_rr[b] = 1; }
                else { rd_accepted[1] = true; local_bank_rr[b] = 0; }
            } else if (r0) {
                rd_accepted[0] = true;
            } else if (r1) {
                rd_accepted[1] = true;
            } else if (w0 && w1) {
                if (local_bank_rr[b] == 0) { direct_wr_accepted[0] = true; local_bank_rr[b] = 1; }
                else { direct_wr_accepted[1] = true; local_bank_rr[b] = 0; }
            } else if (w0) {
                direct_wr_accepted[0] = true;
            } else if (w1) {
                direct_wr_accepted[1] = true;
            } else if (dw) {
                dma_local_wr_accepted = true;
            }
        }

        // Non-local reads (Cache or Bypass Backing / External)
        for (int e = 0; e < 2; ++e) {
            if (!tile_rd_req[e].valid || tile_rd_req[e].addr < 0x2000u) continue;
            uint32_t addr = tile_rd_req[e].addr;
            if (!engs[e].desc.bypass) {
                // Cache lookup
                uint32_t set = (addr >> 5) & 63u;
                uint32_t tag = (addr >> 11) & 0x1fffu;
                uint8_t cb = uint8_t(set & 1u);
                int hit_way = -1;
                for (int w = 0; w < 4; ++w) {
                    if (cache[set][w].valid && cache[set][w].tag == tag) {
                        hit_way = w;
                        break;
                    }
                }
                if (!cache_miss[cb].active) {
                    if (hit_way >= 0) {
                        cache[set][hit_way].rrpv = 0;
                        if (cache[set][hit_way].owner != uint8_t(e)) {
                            cache[set][hit_way].shared = true;
                        }
                        deliveries.push_back({clk + 4, uint8_t(e), tile_rd_req[e].stream,
                                              tile_rd_req[e].slot, addr, cache[set][hit_way].data});
                        rd_accepted[e] = true;
                    } else {
                        cache_miss[cb].active = true;
                        cache_miss[cb].addr = addr;
                        cache_miss[cb].eng = uint8_t(e);
                        cache_miss[cb].is_gather = (tile_rd_req[e].stream == STR_COAL);
                        cache_miss[cb].stream = tile_rd_req[e].stream;
                        cache_miss[cb].slot = tile_rd_req[e].slot;
                        cache_miss[cb].wait_back = (addr < 0x010000u);
                        cache_miss[cb].sent_to_ext = false;
                        cache_miss[cb].wait_ext_resp = false;
                        cache_miss[cb].done_cycle = 0xffffffffu;
                        rd_accepted[e] = true;
                    }
                }
            } else {
                // Bypass
                if (addr < 0x010000u) {
                    if (backing_busy_until < clk) {
                        backing_busy_until = clk + 5;
                        deliveries.push_back({clk + 6, uint8_t(e), tile_rd_req[e].stream,
                                              tile_rd_req[e].slot, addr, load_line(addr)});
                        rd_accepted[e] = true;
                    }
                } else {
                    if (ext_q.size() < 8) {
                        ExtTx tx;
                        tx.id = next_tx_id++;
                        tx.is_write = false;
                        tx.kind = 0;
                        tx.eng = uint8_t(e);
                        tx.stream = tile_rd_req[e].stream;
                        tx.slot = tile_rd_req[e].slot;
                        tx.base_addr = addr;
                        tx.len = 1;
                        ext_q.push_back(tx);
                        rd_accepted[e] = true;
                    }
                }
            }
        }

        // Advance read issue cursors for accepted reads
        for (int e = 0; e < 2; ++e) {
            if (!rd_accepted[e]) continue;
            auto& es = engs[e];
            uint32_t addr = tile_rd_req[e].addr;
            if (addr < 0x2000u) {
                deliveries.push_back({clk + 1, uint8_t(e), tile_rd_req[e].stream,
                                      tile_rd_req[e].slot, addr, load_line(addr)});
            }
            if (tile_rd_req[e].stream == STR_ACT) {
                es.act_rob[es.act_tail] = {true, true, false, addr, {}};
                es.act_tail = (es.act_tail + 1) & 3u;
                es.act_cnt++;
                es.act_last_line = addr;
                // Advance act_fetch cursor past all taps in this line?
                while (es.act_fetch_r < es.desc.h) {
                    uint32_t waddr = es.desc.act + 4u * (es.act_fetch_r * es.desc.act_row_stride_w +
                                                         es.act_fetch_c * es.desc.k + es.act_fetch_t);
                    if ((waddr & ~31u) != es.act_last_line) break;
                    if (++es.act_fetch_t == es.desc.k) {
                        es.act_fetch_t = 0;
                        if (++es.act_fetch_c == es.desc.w) {
                            es.act_fetch_c = 0;
                            es.act_fetch_r++;
                        }
                    }
                }
            } else if (tile_rd_req[e].stream == STR_WT) {
                es.wt_rob[es.wt_tail] = {true, true, false, addr, {}};
                es.wt_tail = (es.wt_tail + 1) & 1u;
                es.wt_cnt++;
                es.wt_last_line = addr;
                uint32_t wt_total = es.desc.wt_reuse ? es.desc.k : uint32_t(es.desc.h) * es.desc.w * es.desc.k;
                while (es.wt_fetch_j < wt_total && ((es.desc.wt + 4u * es.wt_fetch_j) & ~31u) == es.wt_last_line) {
                    es.wt_fetch_j++;
                }
            } else if (tile_rd_req[e].stream == STR_IDX) {
                es.idx_rob[es.idx_tail] = {true, true, false, addr, {}};
                es.idx_tail = (es.idx_tail + 1) & 1u;
                es.idx_cnt++;
                es.idx_last_line = addr;
                uint32_t total = uint32_t(es.desc.h) * es.desc.w * es.desc.k;
                while (es.idx_fetch_j < total && ((es.desc.idx + 2u * es.idx_fetch_j) & ~31u) == es.idx_last_line) {
                    es.idx_fetch_j++;
                }
            } else if (tile_rd_req[e].stream == STR_COAL) {
                es.coal[tile_rd_req[e].slot].req_sent = true;
            } else if (tile_rd_req[e].stream == STR_COMP) {
                auto& rf = es.comp.refill[tile_rd_req[e].slot];
                rf.allocated = true;
                rf.req_sent = true;
                rf.ready = false;
                rf.line_addr = addr;
                es.comp.next_fetch_addr += 32;
            }
        }

        // 9. DMA execution
        if (dma_local_wr_accepted) {
            auto ds = dma_stage.front();
            dma_stage.pop_front();
            retire_dma_line(ds.dst_addr, ds.data, clk);
        }
        if (dma_active && dma_w_row < dma_cur.rows && dma_cur.dst >= 0x800000u) {
            uint16_t rem = dma_cur.lines_per_row - dma_w_line;
            uint16_t blen = std::min<uint16_t>(4, rem);
            if (dma_stage.size() >= blen && ext_q.size() < 8) {
                bool all_ready = true;
                for (uint16_t i = 0; i < blen; ++i) {
                    if (!dma_stage[i].ready) { all_ready = false; break; }
                }
                if (all_ready) {
                    ExtTx tx;
                    tx.id = next_tx_id++;
                    tx.is_write = true;
                    tx.kind = 4;
                    tx.base_addr = dma_stage[0].dst_addr;
                    tx.len = uint8_t(blen);
                    for (uint16_t i = 0; i < blen; ++i) {
                        tx.wdata[i] = dma_stage[i].data;
                        retire_dma_line(dma_stage[i].dst_addr, dma_stage[i].data, clk);
                    }
                    for (uint16_t i = 0; i < blen; ++i) dma_stage.pop_front();
                    dma_w_line += blen;
                    if (dma_w_line >= dma_cur.lines_per_row) {
                        dma_w_line = 0;
                        dma_w_row++;
                    }
                    ext_q.push_back(tx);
                }
            }
        }
        // Track local write cursor advance
        if (dma_local_wr_accepted) {
            dma_w_line++;
            if (dma_w_line >= dma_cur.lines_per_row) {
                dma_w_line = 0;
                dma_w_row++;
            }
        }
        if (dma_active && dma_r_row < dma_cur.rows) {
            uint16_t rem = dma_cur.lines_per_row - dma_r_line;
            uint16_t blen = std::min<uint16_t>(4, rem);
            if (dma_stage.size() + blen <= 8 && ext_q.size() < 8) {
                ExtTx tx;
                tx.id = next_tx_id++;
                tx.is_write = false;
                tx.kind = 3;
                uint32_t saddr = dma_cur.src + 32u * (uint32_t(dma_r_row) * dma_cur.src_row_stride_lines + dma_r_line);
                uint32_t daddr = dma_cur.dst + 32u * (uint32_t(dma_r_row) * dma_cur.dst_row_stride_lines + dma_r_line);
                tx.base_addr = saddr;
                tx.len = uint8_t(blen);
                // Check 128B boundary cross
                if (blen > 1 && ((saddr >> 7) != ((saddr + 32u * (blen - 1)) >> 7))) {
                    tx.split_rem = 1;
                }
                for (uint16_t i = 0; i < blen; ++i) {
                    dma_stage.push_back({false, saddr + 32u * i, daddr + 32u * i, {}});
                }
                dma_read_inflight += blen;
                dma_r_line += blen;
                if (dma_r_line >= dma_cur.lines_per_row) {
                    dma_r_line = 0;
                    dma_r_row++;
                }
                ext_q.push_back(tx);
            }
        }
        if (dma_active && dma_r_row >= dma_cur.rows && dma_w_row >= dma_cur.rows && dma_stage.empty()) {
            dma_active = false;
        }
        if (!dma_active && dma_idx < dma_fifo.size()) {
            dma_cur = dma_fifo[dma_idx++];
            dma_active = true;
            dma_r_row = dma_r_line = 0;
            dma_w_row = dma_w_line = 0;
        }

        // 10. Tile Engines Downstream->Upstream execution
        uint32_t mac_active_lanes_total = 0;
        for (int e = 0; e < 2; ++e) {
            auto& es = engs[e];

            // Check descriptor drain completion (before direct_commit clears this cycle so drain takes 1 cycle)
            uint32_t total_pixels = uint32_t(es.desc.h) * es.desc.w;
            bool drained = es.desc_active && tile_all_taps_consumed(es) && !es.mac_pipe[0].valid && !es.mac_pipe[1].valid &&
                           !es.direct_wr.valid && !es.direct_commit.valid &&
                           (!es.desc.direct || es.pixels_done == total_pixels);
            if (drained) {
                es.desc_active = false;
                es.clear_stream();
                es.just_drained = true;
            }

            // Direct commit completion
            if (es.direct_commit.valid) {
                write_u32(mem, es.direct_commit.addr, es.direct_commit.data);
                retire_tile_pixel(uint32_t(e), es.direct_commit.k, es.direct_commit.data, clk);
                es.direct_commit.valid = false;
                es.pixels_done++;
            }

            if (direct_wr_accepted[e]) {
                es.direct_commit = {true, es.direct_wr.addr, es.direct_wr.data, es.direct_wr.k};
                es.direct_wr.valid = false;
            }

            if (!es.desc_active) {
                if (es.just_drained) {
                    es.just_drained = false;
                    continue;
                }
                // Accept next descriptor if ready
                if (tile_idx[e] < tile_fifo[e].size()) {
                    const TileDesc& nxt = tile_fifo[e][tile_idx[e]];
                    bool acc_blocked = nxt.direct && es.pending_acc_commits > 0;
                    if (!acc_blocked) {
                        tile_idx[e]++;
                        es.clear_stream();
                        es.desc = nxt;
                        es.desc_active = true;
                        es.prev_was_acc = !nxt.direct;

                        // Check loop buffer if wt_reuse
                        if (nxt.wt_reuse) {
                            uint8_t ep = nxt.comp ? es.comp.epoch : 0;
                            int hit = -1;
                            for (int s = 0; s < 4; ++s) {
                                const auto& ls = es.loop_buf[s];
                                if (ls.valid && ls.wt == nxt.wt && ls.k == nxt.k && ls.comp == nxt.comp &&
                                    (!nxt.comp || ls.epoch == ep)) {
                                    hit = s;
                                    break;
                                }
                            }
                            if (hit >= 0) {
                                es.loop_hit = true;
                                es.loop_slot_idx = hit;
                                es.loop_buf[hit].lru_seq = ++es.loop_seq;
                                if (nxt.k > 8 && !nxt.comp) es.wt_fetch_j = 8;
                            } else {
                                es.loop_hit = false;
                                es.startup_stall = 1; // loop miss check overhead
                            }
                        }

                        if (nxt.comp && !(nxt.wt_reuse && es.loop_hit)) {
                            es.comp.active = true;
                            es.comp.next_fetch_addr = nxt.wt;
                            es.comp.rem_vecs = nxt.wt_reuse ? nxt.k : (uint32_t(nxt.h) * nxt.w * nxt.k);
                            // Reserve end bound safely
                            es.comp.end_addr = 0x1000000u;
                        }
                    }
                }
                continue;
            }

            // Active descriptor on engine e:
            if (es.startup_stall > 0) {
                es.startup_stall--;
                continue;
            }

            // MAC Stage 2 -> Direct write / ACC skid / Zero completion
            if (es.mac_pipe[1].valid && mac_en) {
                auto& m1 = es.mac_pipe[1];
                bool can_out = true;
                if (es.desc.direct) {
                    if (m1.is_last_tap && es.direct_wr.valid) can_out = false;
                } else {
                    if (m1.pixel_all_zero) {
                        if (acc_fifo.size() >= 24) can_out = false;
                    } else {
                        if (acc_skid[e].size() >= 2) can_out = false;
                    }
                }
                if (can_out) {
                    if (es.desc.direct) {
                        if (m1.is_first_nz) es.direct_acc = uint32_t(m1.prod);
                        else if (!m1.pixel_all_zero) es.direct_acc += uint32_t(m1.prod);
                        if (m1.is_last_tap) {
                            uint32_t val = m1.pixel_all_zero ? 0u : es.direct_acc;
                            uint32_t out_w = apply_post(val, es.desc.ch_grp, es.desc.post);
                            es.direct_wr = {true, es.desc.out + 4u * m1.p * es.desc.out_stride_w,
                                            out_w, es.desc.k, m1.p};
                            es.direct_acc = 0;
                        }
                    } else {
                        uint32_t dest = es.desc.out + 4u * m1.p * es.desc.out_stride_w;
                        if (m1.pixel_all_zero) {
                            acc_fifo.push_back({uint32_t(e), m1.p, 0u, dest, es.desc.ch_grp, es.desc.post, es.desc.k, true});
                        } else {
                            uint32_t slot = uint32_t(e * 16 + (m1.p & 15u));
                            acc_skid[e].push_back({true, uint32_t(e), m1.p, slot, m1.prod, m1.is_first_nz,
                                                   m1.is_last_tap, dest, es.desc.ch_grp, es.desc.post, es.desc.k});
                        }
                    }
                    m1.valid = false;
                }
            }

            // MAC Stage 1 -> MAC Stage 2
            if (es.mac_pipe[0].valid && !es.mac_pipe[1].valid && mac_en) {
                es.mac_pipe[1] = es.mac_pipe[0];
                es.mac_pipe[0].valid = false;
            }

            // Scanner / Compactor -> MAC Stage 1
            bool mac_any_active = false;
            if (!es.mac_pipe[0].valid && mac_en && es.scan_r < es.desc.h) {
                uint32_t cur_p = es.scan_r * es.desc.w + es.scan_c;
                uint32_t slot_local = cur_p & 15u;
                uint32_t global_slot = uint32_t(e * 16 + slot_local);
                bool acc_slot_blocked = (!es.desc.direct && (acc_pending_mask & (1u << global_slot)) != 0 &&
                                         es.scan_t == 0 && es.beat_rem == 0);
                if (!acc_slot_blocked) {
                    if (es.beat_rem == 1) {
                        if (es.arith_sleeping) {
                            if (!es.arith_waking) { es.arith_waking = true; es.arith_wake_rem = 3; }
                        } else {
                            // Emit 2nd beat of tap
                            es.mac_pipe[0] = {true, es.beat_p, 0, false, es.beat_last_tap, false,
                                              uint32_t(popcnt4(es.beat_lanes) - 2)};
                            mac_active_lanes_total += uint32_t(popcnt4(es.beat_lanes) - 2);
                            mac_any_active = true;
                            es.beat_rem = 0;
                            if (++es.scan_t == es.desc.k) {
                                es.scan_t = 0;
                                es.cur_pix_had_nz = false;
                                if (!es.desc.direct) {
                                    acc_pending_mask |= (1u << global_slot);
                                    es.pending_acc_commits++;
                                }
                                if (++es.scan_c == es.desc.w) { es.scan_c = 0; es.scan_r++; }
                            }
                        }
                    } else {
                        // Helper to check/get tap word for (r, c, t)
                        auto tap_ready = [&](uint32_t off_t, uint32_t& out_a, uint32_t& out_w) -> bool {
                            uint32_t t = es.scan_t + off_t;
                            if (t >= es.desc.k) return false;
                            // Check act
                            if (!es.desc.gather) {
                                uint32_t wa = es.desc.act + 4u * (es.scan_r * es.desc.act_row_stride_w +
                                                                  es.scan_c * es.desc.k + t);
                                uint32_t la = wa & ~31u;
                                bool found = false;
                                for (int i = 0; i < es.act_cnt; ++i) {
                                    uint8_t idx = (es.act_head + i) & 3u;
                                    if (es.act_rob[idx].ready && es.act_rob[idx].line_addr == la) {
                                        out_a = es.act_rob[idx].data.word((wa >> 2) & 7u);
                                        found = true;
                                        break;
                                    }
                                }
                                if (!found) return false;
                            } else {
                                if (es.asm_fifo.size() <= off_t) return false;
                                const auto& ae = es.asm_fifo[off_t];
                                if (ae.zero) out_a = 0;
                                else if (!es.coal[ae.coal_slot].ready) return false;
                                else out_a = es.coal[ae.coal_slot].data.word(ae.word_sel);
                            }

                            // Check wt
                            if (es.desc.wt_reuse && t < 8) {
                                if (es.loop_hit) {
                                    out_w = es.loop_buf[es.loop_slot_idx].words[t];
                                    return true;
                                }
                                if (t < es.loop_cap_cnt) {
                                    out_w = es.loop_cap_words[t];
                                    return true;
                                }
                            }
                            if (!es.desc.comp) {
                                uint32_t j = es.desc.wt_reuse ? t : (cur_p * es.desc.k + t);
                                uint32_t wa = es.desc.wt + 4u * j;
                                uint32_t la = wa & ~31u;
                                for (int i = 0; i < es.wt_cnt; ++i) {
                                    uint8_t idx = (es.wt_head + i) & 1u;
                                    if (es.wt_rob[idx].ready && es.wt_rob[idx].line_addr == la) {
                                        out_w = es.wt_rob[idx].data.word((wa >> 2) & 7u);
                                        return true;
                                    }
                                }
                                return false;
                            } else {
                                uint32_t need_idx = es.desc.wt_reuse ? (t - es.loop_cap_cnt) : off_t;
                                if (es.comp.dec_q.size() <= need_idx) return false;
                                out_w = es.comp.dec_q[need_idx];
                                return true;
                            }
                        };

                        auto pop_consumed_tap = [&]() {
                            if (!es.desc.gather) {
                                uint32_t wa = es.desc.act + 4u * (es.scan_r * es.desc.act_row_stride_w +
                                                                  es.scan_c * es.desc.k + es.scan_t);
                                uint32_t next_wa = 0;
                                bool has_next = false;
                                if (es.scan_t + 1 < es.desc.k) {
                                    next_wa = wa + 4;
                                    has_next = true;
                                } else if (es.scan_c + 1 < es.desc.w) {
                                    next_wa = wa + 4;
                                    has_next = true;
                                } else if (es.scan_r + 1 < es.desc.h) {
                                    next_wa = es.desc.act + 4u * ((es.scan_r + 1) * es.desc.act_row_stride_w);
                                    has_next = true;
                                }
                                if (es.act_cnt > 0 && (!has_next || (next_wa & ~31u) != es.act_rob[es.act_head].line_addr)) {
                                    es.act_rob[es.act_head] = RobEntry{};
                                    es.act_head = (es.act_head + 1) & 3u;
                                    es.act_cnt--;
                                }
                            } else {
                                auto ae = es.asm_fifo.front();
                                es.asm_fifo.pop_front();
                                if (!ae.zero) {
                                    if (--es.coal[ae.coal_slot].ref_count == 0) {
                                        es.coal[ae.coal_slot] = CoalSlot{};
                                    }
                                }
                            }

                            if (es.desc.wt_reuse && es.scan_t < 8 && es.loop_hit) {
                                // came from loop buffer
                            } else if (es.desc.wt_reuse && es.scan_t < 8 && es.scan_t < es.loop_cap_cnt) {
                                // already captured
                            } else if (!es.desc.comp) {
                                uint32_t j = es.desc.wt_reuse ? es.scan_t : (cur_p * es.desc.k + es.scan_t);
                                uint32_t wa = es.desc.wt + 4u * j;
                                bool pop_line = false;
                                if (es.desc.wt_reuse) {
                                    if (es.scan_t + 1 == es.desc.k || ((wa + 4u) & ~31u) != (wa & ~31u)) {
                                        if (es.scan_t + 1 == es.desc.k && es.desc.k > 8 &&
                                            (es.scan_r * es.desc.w + es.scan_c + 1 < uint32_t(es.desc.h) * es.desc.w)) {
                                            // keep if reused in next pixel!
                                        } else {
                                            pop_line = true;
                                        }
                                    }
                                } else {
                                    if (j + 1 == uint32_t(es.desc.h) * es.desc.w * es.desc.k ||
                                        ((wa + 4u) & ~31u) != (wa & ~31u)) {
                                        pop_line = true;
                                    }
                                }
                                if (pop_line && es.wt_cnt > 0 && es.wt_rob[es.wt_head].line_addr == (wa & ~31u)) {
                                    es.wt_rob[es.wt_head] = RobEntry{};
                                    es.wt_head = (es.wt_head + 1) & 1u;
                                    es.wt_cnt--;
                                }
                                // Capture if needed
                                if (es.desc.wt_reuse && !es.loop_hit && es.scan_t < 8 && es.scan_t == es.loop_cap_cnt) {
                                    // Wait: word already captured when first used
                                }
                            } else {
                                uint32_t w = es.comp.dec_q.front();
                                es.comp.dec_q.pop_front();
                                if (es.desc.wt_reuse && !es.loop_hit && es.scan_t < 8 && es.scan_t == es.loop_cap_cnt) {
                                    es.loop_cap_words[es.loop_cap_cnt++] = w;
                                }
                            }
                        };

                        uint32_t a0 = 0, w0 = 0;
                        if (tap_ready(0, a0, w0)) {
                            // Capture dense reuse word if needed
                            if (es.desc.wt_reuse && !es.loop_hit && !es.desc.comp && es.scan_t < 8 && es.scan_t == es.loop_cap_cnt) {
                                es.loop_cap_words[es.loop_cap_cnt++] = w0;
                            }
                            uint32_t m0 = active_lane_mask(a0, w0);
                            if (m0 == 0) {
                                // Try skipping 2 taps in same pixel
                                uint32_t a1 = 0, w1 = 0;
                                bool can_skip2 = false;
                                if (es.scan_t + 1 < es.desc.k && tap_ready(1, a1, w1)) {
                                    if (es.desc.wt_reuse && !es.loop_hit && !es.desc.comp && (es.scan_t + 1) < 8 && (es.scan_t + 1) == es.loop_cap_cnt) {
                                        es.loop_cap_words[es.loop_cap_cnt++] = w1;
                                    }
                                    if (active_lane_mask(a1, w1) == 0) can_skip2 = true;
                                }
                                pop_consumed_tap();
                                es.scan_t++;
                                if (can_skip2) {
                                    pop_consumed_tap();
                                    es.scan_t++;
                                }
                                if (es.scan_t == es.desc.k) {
                                    if (!es.cur_pix_had_nz) {
                                        // All-zero pixel!
                                        es.mac_pipe[0] = {true, cur_p, 0, false, true, true, 0};
                                        if (!es.desc.direct) {
                                            es.pending_acc_commits++;
                                        }
                                    } else {
                                        // Previous tap already went to MAC; mark pixel completion via zero-tap?
                                        //Wait: if last tap was nonzero it already had is_last_tap, if earlier tap was nonzero
                                        // we need a zero-prod completion beat for this pixel!
                                        es.mac_pipe[0] = {true, cur_p, 0, false, true, false, 0};
                                        if (!es.desc.direct) {
                                            acc_pending_mask |= (1u << global_slot);
                                            es.pending_acc_commits++;
                                        }
                                    }
                                    es.scan_t = 0;
                                    es.cur_pix_had_nz = false;
                                    if (++es.scan_c == es.desc.w) { es.scan_c = 0; es.scan_r++; }
                                }
                            } else {
                                // Active nonzero tap
                                if (es.arith_sleeping) {
                                    if (!es.arith_waking) { es.arith_waking = true; es.arith_wake_rem = 3; }
                                } else {
                                    bool first_nz = !es.cur_pix_had_nz;
                                    es.cur_pix_had_nz = true;
                                    int pc = popcnt4(m0);
                                    int32_t dot = mac_dot(a0, w0);
                                    bool last_tap = (es.scan_t + 1 == es.desc.k);
                                    pop_consumed_tap();
                                    if (pc <= 2) {
                                        es.mac_pipe[0] = {true, cur_p, dot, first_nz, last_tap, false, uint32_t(pc)};
                                        mac_active_lanes_total += uint32_t(pc);
                                        mac_any_active = true;
                                        if (++es.scan_t == es.desc.k) {
                                            es.scan_t = 0;
                                            es.cur_pix_had_nz = false;
                                            if (!es.desc.direct) {
                                                acc_pending_mask |= (1u << global_slot);
                                                es.pending_acc_commits++;
                                            }
                                            if (++es.scan_c == es.desc.w) { es.scan_c = 0; es.scan_r++; }
                                        }
                                    } else {
                                        es.mac_pipe[0] = {true, cur_p, dot, first_nz, false, false, 2};
                                        mac_active_lanes_total += 2;
                                        mac_any_active = true;
                                        es.beat_rem = 1;
                                        es.beat_p = cur_p;
                                        es.beat_last_tap = last_tap;
                                        es.beat_lanes = m0;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Update arith idle
            if (!mac_any_active && !es.mac_pipe[0].valid && !es.mac_pipe[1].valid) {
                if (!es.arith_sleeping) {
                    es.arith_idle++;
                    if (es.arith_idle >= 17) es.arith_sleeping = true;
                }
            } else {
                es.arith_idle = 0;
            }

            // Commit loop buffer capture once pixel 0 finishes capture
            if (es.desc.wt_reuse && !es.loop_hit && es.loop_slot_idx < 0 &&
                es.loop_cap_cnt == std::min<uint8_t>(es.desc.k, 8)) {
                if (!es.desc.comp || !es.comp.saw_reload) {
                    int vic = -1;
                    uint64_t best = UINT64_MAX;
                    for (int s = 0; s < 4; ++s) {
                        if (!es.loop_buf[s].valid) { vic = s; break; }
                        if (es.loop_buf[s].lru_seq < best) { best = es.loop_buf[s].lru_seq; vic = s; }
                    }
                    auto& ls = es.loop_buf[vic];
                    ls.valid = true;
                    ls.wt = es.desc.wt;
                    ls.k = es.desc.k;
                    ls.comp = es.desc.comp;
                    ls.epoch = es.desc.comp ? es.comp.epoch : 0;
                    ls.lru_seq = ++es.loop_seq;
                    ls.words = es.loop_cap_words;
                    es.loop_slot_idx = vic;
                }
            }

            // COMP Decoder step
            if (es.comp.active && es.comp.rem_vecs > 0 && es.comp.dec_q.size() < 4) {
                auto& cp = es.comp;
                if (cp.zrun_rem > 0) {
                    int push_n = std::min<int>({int(cp.zrun_rem), 2, 4 - int(cp.dec_q.size())});
                    for (int i = 0; i < push_n; ++i) {
                        cp.dec_q.push_back(0u);
                        cp.zrun_rem--;
                        cp.rem_vecs--;
                    }
                } else if (cp.in_sbm) {
                    // Unpack up to 2 bytes/cycle
                    int bytes_this = std::min<int>(2, cp.sbm_bytes_rem);
                    if (cp.avail_bits() >= uint32_t(8 * bytes_this)) {
                        for (int i = 0; i < bytes_this; ++i) {
                            while (cp.sbm_lane_pos < 4 && !((cp.sbm_mask >> cp.sbm_lane_pos) & 1u)) {
                                cp.sbm_lane_pos++;
                            }
                            uint32_t bv = cp.peek_bits(8);
                            cp.consume_bits(8);
                            cp.sbm_word |= (bv << (8 * cp.sbm_lane_pos));
                            cp.sbm_lane_pos++;
                            cp.sbm_bytes_rem--;
                        }
                        if (cp.sbm_bytes_rem == 0) {
                            cp.dec_q.push_back(cp.sbm_word);
                            cp.rem_vecs--;
                            cp.in_sbm = false;
                        }
                    }
                } else if (cp.avail_bits() >= 2) {
                    uint32_t tag = cp.peek_bits(2);
                    if (tag == 0 && cp.avail_bits() >= 34) {
                        cp.consume_bits(2);
                        uint32_t w = cp.peek_bits(32);
                        cp.consume_bits(32);
                        cp.dec_q.push_back(w);
                        cp.rem_vecs--;
                    } else if (tag == 1 && cp.avail_bits() >= 6) {
                        cp.consume_bits(2);
                        uint32_t rl = std::min<uint32_t>(cp.rem_vecs, cp.peek_bits(4) + 1);
                        cp.consume_bits(4);
                        int push_n = std::min<int>({int(rl), 2, 4 - int(cp.dec_q.size())});
                        for (int i = 0; i < push_n; ++i) {
                            cp.dec_q.push_back(0u);
                            cp.rem_vecs--;
                            rl--;
                        }
                        cp.zrun_rem = uint8_t(rl);
                    } else if (tag == 2 && cp.avail_bits() >= 3) {
                        uint32_t sub = cp.peek_bits(3);
                        if (sub == 6 && cp.avail_bits() >= 39) { // PAL_RELOAD
                            cp.consume_bits(3);
                            uint8_t base = uint8_t(cp.peek_bits(4));
                            cp.consume_bits(4);
                            for (int j = 0; j < 4; ++j) {
                                int8_t v = int8_t(cp.peek_bits(8));
                                cp.consume_bits(8);
                                uint8_t idx = (base + j) & 15u;
                                cp.palette[idx] = v;
                                cp.pal_busy_until[idx] = clk + (j / 2) + 1;
                            }
                            cp.epoch = (cp.epoch + 1) & 15u;
                            cp.saw_reload = true;
                        } else if (sub == 2 && cp.avail_bits() >= 19) { // PAL4
                            uint32_t tmp = cp.peek_bits(19) >> 3;
                            bool busy = false;
                            std::array<uint8_t, 4> idxs{};
                            for (int j = 0; j < 4; ++j) {
                                idxs[j] = uint8_t((tmp >> (4 * j)) & 15u);
                                if (cp.pal_busy_until[idxs[j]] > clk) busy = true;
                            }
                            if (!busy) {
                                cp.consume_bits(19);
                                uint32_t w = 0;
                                for (int j = 0; j < 4; ++j) {
                                    w |= (uint32_t(uint8_t(cp.palette[idxs[j]])) << (8 * j));
                                }
                                cp.dec_q.push_back(w);
                                cp.rem_vecs--;
                            }
                        }
                    } else if (tag == 3 && cp.avail_bits() >= 6) {
                        cp.consume_bits(2);
                        uint8_t mask = uint8_t(cp.peek_bits(4));
                        cp.consume_bits(4);
                        int pop = popcnt4(mask);
                        if (pop == 0) {
                            cp.dec_q.push_back(0u);
                            cp.rem_vecs--;
                        } else {
                            cp.in_sbm = true;
                            cp.sbm_mask = mask;
                            cp.sbm_bytes_rem = uint8_t(pop);
                            cp.sbm_lane_pos = 0;
                            cp.sbm_word = 0;
                        }
                    }
                }
            }

            // GATHER index inspection (2 taps/cycle)
            if (es.desc.gather) {
                uint32_t total = uint32_t(es.desc.h) * es.desc.w * es.desc.k;
                for (int insp = 0; insp < 2 && es.idx_insp_j < total && es.asm_fifo.size() < 16; ++insp) {
                    uint32_t ia = es.desc.idx + 2u * es.idx_insp_j;
                    uint32_t il = ia & ~31u;
                    int r_slot = -1;
                    for (int i = 0; i < es.idx_cnt; ++i) {
                        uint8_t s = (es.idx_head + i) & 1u;
                        if (es.idx_rob[s].ready && es.idx_rob[s].line_addr == il) { r_slot = s; break; }
                    }
                    if (r_slot < 0) break;
                    uint16_t raw = es.idx_rob[r_slot].data.half((ia >> 1) & 15u);
                    if (raw == 0xffffu) {
                        es.asm_fifo.push_back({true, 0, 0});
                    } else {
                        uint32_t r = es.idx_insp_j / (uint32_t(es.desc.w) * es.desc.k);
                        uint32_t wa = es.desc.act + 4u * (r * es.desc.act_row_stride_w + (raw & 0xfffu));
                        uint32_t la = wa & ~31u;
                        int cs = -1;
                        for (int s = 0; s < 4; ++s) {
                            if (es.coal[s].allocated && es.coal[s].line_addr == la && es.coal[s].ref_count < 8) {
                                cs = s;
                                break;
                            }
                        }
                        if (cs < 0) {
                            for (int s = 0; s < 4; ++s) {
                                if (!es.coal[s].allocated) { cs = s; break; }
                            }
                            if (cs < 0) break; // stall on full coalescing table
                            es.coal[cs] = {true, false, false, la, 0, {}};
                        }
                        es.coal[cs].ref_count++;
                        es.asm_fifo.push_back({false, uint8_t(cs), uint8_t((wa >> 2) & 7u)});
                    }
                    uint32_t next_ia = ia + 2u;
                    es.idx_insp_j++;
                    if (es.idx_insp_j == total || (next_ia & ~31u) != il) {
                        if (es.idx_cnt > 0 && es.idx_rob[es.idx_head].line_addr == il) {
                            es.idx_rob[es.idx_head] = RobEntry{};
                            es.idx_head = (es.idx_head + 1) & 1u;
                            es.idx_cnt--;
                        }
                    }
                }
            }

            // Check descriptor drain happens at top of next cycle (after direct_commit finishes)
        }

        // 11. Activity accumulator update (10-bit saturating)
        uint32_t heat = (mac_active_lanes_total + vec_active_lanes);
        uint32_t heat_sq = heat * heat;
        if (act_accum + heat_sq >= 8u) {
            act_accum = std::min<uint32_t>(1023u, act_accum + heat_sq - 8u);
        } else {
            act_accum = 0;
        }
        if (throttle_tier == 0) {
            if (act_accum >= 768) throttle_tier = 2;
            else if (act_accum >= 384) throttle_tier = 1;
        } else if (throttle_tier == 1) {
            if (act_accum >= 768) throttle_tier = 2;
            else if (act_accum <= 256) throttle_tier = 0;
        } else {
            if (act_accum <= 512) throttle_tier = 1;
        }
    }

    total_cycles = max_cycles;
    status = 2;
}
