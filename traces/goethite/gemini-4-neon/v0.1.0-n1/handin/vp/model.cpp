#include "model.h"
#include <algorithm>
#include <cstring>

static const std::array<int8_t, 16> RESET_PALETTE = {
    0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8
};

void CacheBank::reset() {
    for (auto& s : sets) {
        for (auto& w : s) {
            w = {};
        }
    }
    idle_cnt = 0;
    hit_active_until = 0;
    sleeping = false;
    wake_rem = 0;
    mshr_state = 0;
    mshr = {};
    mshr_timer = 0;
    miss_skid.clear();
    arb_rr = -1;
}

void BackingSram::reset() {
    busy_rem = 0;
    arb_rr = -1;
    active = false;
    client = -1;
    addr = 0;
    eng = 0;
    stream = 0;
    row = 0;
    miss_req = {};
}

void TileEngine::reset(int eng_id) {
    id = eng_id;
    desc_fifo.clear();
    active = false;
    fifo_presented = false;
    drain_pending = false;
    desc = {};
    total_pixels = 0;
    total_taps = 0;
    act_line_seq.clear();
    act_seq_idx = 0;
    act_req_done = false;
    act_rob.clear();
    wt_line_seq.clear();
    wt_seq_idx = 0;
    wt_req_done = false;
    wt_rob.clear();
    idx_req_line = 0;
    idx_total_lines = 0;
    idx_req_done = true;
    idx_rob.clear();
    for (auto& cs : coal) cs = {};
    coal_fetch_q.clear();
    asm_fifo.clear();
    ins_r = ins_c = ins_t = ins_j = 0;
    ins_done = true;
    for (auto& s : loop_buf) s = {};
    lb_use_seq = 0;
    loop_mode = 0;
    loop_slot = -1;
    start_epoch = 0;
    capture_count = 0;
    capture_saw_reload = false;
    capture_committed = false;
    capture_commit_stall = false;
    capture_words.fill(0);
    comp_req_seg = 0;
    comp_wt_req_valid = false;
    comp_refill.clear();
    comp_seg_head = 0;
    comp_seg_count = 0;
    comp_bit_pos = 0;
    comp_aligned_cross = false;
    comp_rem_vecs = 0;
    comp_decode_done = true;
    comp_zrun_rem = 0;
    comp_sbm_active = false;
    comp_sbm_mask = 0;
    comp_sbm_lane_cur = 0;
    comp_sbm_rem_bytes = 0;
    comp_sbm_word = 0;
    comp_dec_q.clear();
    palette = RESET_PALETTE;
    pal_busy.fill(false);
    pal_wr_active = false;
    pal_wr_base = 0;
    pal_wr_phase = 0;
    pal_wr_vals.fill(0);
    epoch = 0;
    read_arb_last = 2; // ring {1:act, 0:idx, 2:wt} -> starts with act (or idx if gather)
    held_read_stream = -1;
    held_read_addr = 0;
    held_read_row = 0;
    r = c = t = p = 0;
    scan_done = false;
    pixel_had_nz = false;
    second_beat_pending = false;
    second_beat_sum = 0;
    second_beat_lanes = 0;
    mac_s1 = {};
    mac_s2 = {};
    direct_acc = 0;
    direct_wr = {};
    mac_idle_cnt = 0;
    mac_sleeping = false;
    mac_wake_rem = 0;
}

uint32_t TileEngine::comp_avail_bits() const {
    return comp_seg_count * 256u - comp_bit_pos;
}

uint32_t TileEngine::comp_peek_bits(uint32_t offset, uint32_t n) const {
    uint32_t val = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t bp = comp_bit_pos + offset + i;
        uint32_t seg = (comp_seg_head + (bp / 256u)) % 3u;
        uint32_t in_seg = bp % 256u;
        uint32_t bit = (comp_segs[seg][in_seg / 8u] >> (in_seg % 8u)) & 1u;
        val |= (bit << i);
    }
    return val;
}

uint32_t TileEngine::comp_get_bits(uint32_t n) {
    uint32_t val = comp_peek_bits(0, n);
    comp_bit_pos += n;
    return val;
}

void TileEngine::start_desc(const TileDesc& d) {
    active = true;
    drain_pending = false;
    desc = d;
    total_pixels = d.h * d.w;
    total_taps = total_pixels * d.k;
    r = c = t = p = 0;
    scan_done = false;
    pixel_had_nz = false;
    second_beat_pending = false;
    second_beat_sum = 0;
    second_beat_lanes = 0;
    mac_s1 = {};
    mac_s2 = {};
    direct_acc = 0;
    direct_wr = {};
    // Note: read_arb_last persists across descriptors!
    held_read_stream = -1;
    held_read_addr = 0;
    held_read_row = 0;

    act_rob.clear();
    wt_rob.clear();
    idx_rob.clear();
    for (auto& cs : coal) cs = {};
    coal_fetch_q.clear();
    asm_fifo.clear();
    comp_refill.clear();
    comp_seg_head = 0;
    comp_seg_count = 0;
    comp_bit_pos = 0;
    comp_aligned_cross = false;
    comp_zrun_rem = 0;
    comp_sbm_active = false;
    comp_dec_q.clear();

    // Activation / Gather setup
    act_line_seq.clear();
    act_seq_idx = 0;
    if (!d.gather) {
        for (uint32_t rr = 0; rr < d.h; ++rr) {
            uint32_t rs = d.act + 4u * rr * d.act_row_stride_w;
            uint32_t re = rs + 4u * (d.w * d.k - 1);
            for (uint32_t la = rs & ~31u; la <= (re & ~31u); la += 32u) {
                act_line_seq.push_back({rr, la});
            }
        }
        act_req_done = act_line_seq.empty();
        idx_req_done = true;
        ins_done = true;
    } else {
        act_req_done = true; // gather uses coal_fetch_q instead of act_line_seq
        idx_req_line = 0;
        idx_total_lines = (total_taps + 15u) / 16u;
        idx_req_done = (idx_total_lines == 0);
        ins_r = ins_c = ins_t = ins_j = 0;
        ins_done = (total_taps == 0);
    }

    // Loop buffer lookup for wt_reuse == 1
    loop_mode = 0;
    loop_slot = -1;
    start_epoch = epoch;
    capture_count = 0;
    capture_saw_reload = false;
    capture_committed = false;
    capture_commit_stall = false;
    capture_words.fill(0);

    if (d.reuse) {
        int hit = -1;
        for (int s = 0; s < 4; ++s) {
            if (loop_buf[s].valid && loop_buf[s].wt == d.wt && loop_buf[s].k == d.k &&
                loop_buf[s].comp == d.comp && (!d.comp || loop_buf[s].epoch == epoch)) {
                hit = s;
                break;
            }
        }
        if (hit >= 0) {
            loop_mode = 1; // REPLAY
            loop_slot = hit;
            loop_buf[hit].last_used = ++lb_use_seq;
        } else {
            loop_mode = 2; // CAPTURE
        }
    }

    // Weight stream setup (DENSE vs COMP)
    wt_line_seq.clear();
    wt_seq_idx = 0;
    comp_req_seg = 0;
    comp_wt_req_valid = false;
    comp_rem_vecs = 0;
    comp_decode_done = true;

    if (!d.comp) {
        if (!d.reuse) {
            uint32_t wt_lines = (total_taps + 7u) / 8u;
            for (uint32_t l = 0; l < wt_lines; ++l) {
                wt_line_seq.push_back({l, d.wt + 32u * l});
            }
        } else {
            // Reuse DENSE:
            // If CAPTURE, fetch line 0 (t=0..min(k,8)-1) once for pixel 0!
            // If k > 8, also fetch line 1 (wt+32, t=8..k-1) once per pixel!
            if (loop_mode == 2) {
                wt_line_seq.push_back({0x80000000u, d.wt});
            }
            if (d.k > 8) {
                for (uint32_t px = 0; px < total_pixels; ++px) {
                    wt_line_seq.push_back({px, d.wt + 32u});
                }
            }
        }
        wt_req_done = wt_line_seq.empty();
    } else {
        // COMP mode
        if (loop_mode == 1) {
            // Replay from loop buffer! No COMP reads or decoding needed!
            wt_req_done = true;
            comp_decode_done = true;
            comp_rem_vecs = 0;
        } else {
            wt_req_done = false;
            comp_decode_done = false;
            comp_rem_vecs = d.reuse ? d.k : total_taps;
        }
    }
}

bool TileEngine::has_pending_reads(uint32_t cur_cycle) const {
    if (held_read_stream >= 0 || comp_wt_req_valid) return true;
    for (const auto& l : act_rob) if (!l.ready || l.ready_cycle > cur_cycle) return true;
    for (const auto& l : wt_rob) if (!l.ready || l.ready_cycle > cur_cycle) return true;
    for (const auto& l : idx_rob) if (!l.ready || l.ready_cycle > cur_cycle) return true;
    for (const auto& cs : coal) if (cs.valid && cs.req_sent && (!cs.ready || cs.ready_cycle > cur_cycle)) return true;
    for (const auto& c : comp_refill) if (!c.ready || c.ready_cycle > cur_cycle) return true;
    return false;
}

bool TileEngine::is_draining(uint32_t cur_cycle) const {
    return !scan_done || mac_s1.valid || mac_s2.valid || direct_wr.valid || has_pending_reads(cur_cycle) || pal_wr_active;
}

DeviceModel::DeviceModel() : mem(MEM_SIZE, 0) {
    reset();
}

void DeviceModel::reset() {
    std::fill(mem.begin(), mem.end(), 0);
    status = 0;
    total_cycles = 0;
    retired.fill(0);
    crc_state.fill(0xffffffffu);
    crc_started.fill(false);
    last_ckpt_cycle.fill(0);
    ckpt_idx.fill(0);
    ckpts.clear();
    tiles[0].reset(0);
    tiles[1].reset(1);
    dma_fifo.clear();
    local_bank_rr.fill(-1);
    cache_banks[0].reset();
    cache_banks[1].reset();
    backing_sram.reset();
    act_acc = 0;
    throttle_tier = 0;
    throttle_phase = 0;
    cur_cycle = 0;
}

bool DeviceModel::push_tile_desc(int eng, const uint32_t w[8]) {
    if (eng < 0 || eng > 1 || tiles[eng].desc_fifo.size() >= 64) return false;
    TileDesc d;
    d.act = w[0];
    d.wt = w[1];
    d.idx = w[2];
    d.out = w[3];
    d.h = (w[4] >> 24) & 0xffu;
    d.w = (w[4] >> 16) & 0xffu;
    d.k = (w[4] >> 8) & 0xffu;
    d.ch_grp = w[4] & 0xffu;
    d.act_row_stride_w = w[5] & 0xffffu;
    d.out_stride_w = (w[5] >> 16) & 0xffffu;
    uint32_t f = w[6];
    d.comp = (f & 1u) != 0;
    d.gather = (f & 2u) != 0;
    d.reuse = (f & 4u) != 0;
    d.bypass = (f & 8u) != 0;
    d.direct = (f & 16u) != 0;
    d.post = (f >> 5) & 3u;
    tiles[eng].desc_fifo.push_back(d);
    return true;
}

bool DeviceModel::push_dma_desc(const uint32_t w[5]) {
    if (dma_fifo.size() >= 32) return false;
    DmaDesc d;
    d.src = w[0];
    d.dst = w[1];
    d.lines_per_row = w[2] & 0xffffu;
    d.rows = (w[2] >> 16) & 0xffffu;
    d.src_row_stride_lines = w[3] & 0xffffu;
    d.dst_row_stride_lines = (w[3] >> 16) & 0xffffu;
    dma_fifo.push_back(d);
    return true;
}

uint32_t DeviceModel::crc_value(int eng) const {
    return crc_started[eng] ? (crc_state[eng] ^ 0xffffffffu) : 0u;
}

void DeviceModel::crc_feed_byte(int eng, uint8_t b) {
    crc_started[eng] = true;
    uint32_t s = crc_state[eng] ^ b;
    for (int i = 0; i < 8; ++i) {
        s = (s >> 1) ^ ((s & 1u) ? 0xedb88320u : 0u);
    }
    crc_state[eng] = s;
}

void DeviceModel::crc_feed_word(int eng, uint32_t v) {
    crc_feed_byte(eng, static_cast<uint8_t>(v & 0xffu));
    crc_feed_byte(eng, static_cast<uint8_t>((v >> 8) & 0xffu));
    crc_feed_byte(eng, static_cast<uint8_t>((v >> 16) & 0xffu));
    crc_feed_byte(eng, static_cast<uint8_t>((v >> 24) & 0xffu));
}

void DeviceModel::retire_tile_pixel(int eng, uint32_t k, uint32_t out_val, uint32_t cycle_now) {
    crc_feed_word(eng, out_val);
    uint32_t prev = retired[eng];
    uint32_t next = prev + k;
    retired[eng] = next;
    if ((next / 128u) > (prev / 128u)) {
        CkptRecord rec;
        rec.eng = static_cast<uint32_t>(eng);
        rec.idx = ++ckpt_idx[eng];
        rec.delta_cycles = cycle_now - last_ckpt_cycle[eng];
        rec.crc = crc_value(eng);
        ckpts.push_back(rec);
        last_ckpt_cycle[eng] = cycle_now;
    }
}

uint32_t DeviceModel::read_mem_word(uint32_t addr) const {
    return uint32_t(mem[addr]) |
           (uint32_t(mem[addr + 1]) << 8) |
           (uint32_t(mem[addr + 2]) << 16) |
           (uint32_t(mem[addr + 3]) << 24);
}

void DeviceModel::write_mem_word(uint32_t addr, uint32_t val) {
    mem[addr] = static_cast<uint8_t>(val & 0xffu);
    mem[addr + 1] = static_cast<uint8_t>((val >> 8) & 0xffu);
    mem[addr + 2] = static_cast<uint8_t>((val >> 16) & 0xffu);
    mem[addr + 3] = static_cast<uint8_t>((val >> 24) & 0xffu);
}

static uint32_t lane_active_mask(uint32_t aw, uint32_t ww) {
    uint32_t m = 0;
    for (int i = 0; i < 4; ++i) {
        int8_t a = static_cast<int8_t>((aw >> (8 * i)) & 0xffu);
        int8_t w = static_cast<int8_t>((ww >> (8 * i)) & 0xffu);
        if (a != 0 && w != 0) m |= (1u << i);
    }
    return m;
}

static void compute_beats(uint32_t aw, uint32_t ww,
                          int32_t& beat1_sum, uint32_t& beat1_lanes,
                          int32_t& beat2_sum, uint32_t& beat2_lanes) {
    int32_t prods[4];
    int cnt = 0;
    for (int i = 0; i < 4; ++i) {
        int8_t a = static_cast<int8_t>((aw >> (8 * i)) & 0xffu);
        int8_t w = static_cast<int8_t>((ww >> (8 * i)) & 0xffu);
        if (a != 0 && w != 0) {
            prods[cnt++] = int32_t(a) * int32_t(w);
        }
    }
    beat1_sum = 0;
    beat1_lanes = 0;
    beat2_sum = 0;
    beat2_lanes = 0;
    if (cnt >= 1) { beat1_sum += prods[0]; beat1_lanes++; }
    if (cnt >= 2) { beat1_sum += prods[1]; beat1_lanes++; }
    if (cnt >= 3) { beat2_sum += prods[2]; beat2_lanes++; }
    if (cnt >= 4) { beat2_sum += prods[3]; beat2_lanes++; }
}

// Helper: find ready line in ROB matching (row, line_addr) for act, or line_addr for wt
static const RobLine* find_rob_line_act(const std::deque<RobLine>& rob, uint32_t row, uint32_t line_addr, uint32_t cur_cycle) {
    for (const auto& entry : rob) {
        if (entry.valid && entry.ready && entry.row == row && entry.line_addr == line_addr && entry.ready_cycle <= cur_cycle) {
            return &entry;
        }
    }
    return nullptr;
}
static const RobLine* find_rob_line_wt(const std::deque<RobLine>& rob, uint32_t tag, uint32_t line_addr, uint32_t cur_cycle) {
    for (const auto& entry : rob) {
        if (entry.valid && entry.ready && entry.row == tag && entry.line_addr == line_addr && entry.ready_cycle <= cur_cycle) {
            return &entry;
        }
    }
    return nullptr;
}

static void complete_rob_line(TileEngine& te, int stream, uint32_t row, uint32_t line_addr,
                              uint32_t ready_cycle, const DeviceModel& dm) {
    if (stream == 2 && te.desc.comp) {
        for (auto& c : te.comp_refill) {
            if (c.valid && !c.ready && c.seg_idx == row && c.line_addr == line_addr) {
                c.ready = true;
                c.ready_cycle = ready_cycle;
                std::memcpy(c.bytes.data(), dm.mem.data() + line_addr, 32);
                return;
            }
        }
        return;
    }
    if (stream == 1 && te.desc.gather) {
        uint32_t slot = row;
        if (slot < 4 && te.coal[slot].valid && !te.coal[slot].ready && te.coal[slot].line_addr == line_addr) {
            te.coal[slot].ready = true;
            te.coal[slot].ready_cycle = ready_cycle;
            for (int i = 0; i < 8; ++i) te.coal[slot].words[i] = dm.read_mem_word(line_addr + 4u * i);
        }
        return;
    }
    auto& rob = (stream == 2) ? te.wt_rob : ((stream == 1) ? te.act_rob : te.idx_rob);
    for (auto& entry : rob) {
        if (entry.valid && !entry.ready && entry.line_addr == line_addr && entry.row == row) {
            entry.ready = true;
            entry.ready_cycle = ready_cycle;
            for (int i = 0; i < 8; ++i) entry.words[i] = dm.read_mem_word(line_addr + 4u * i);
            return;
        }
    }
}

void DeviceModel::step_cycle() {
    // cur_cycle is 1-based completed clock count for this cycle
    cur_cycle++;

    // Determine throttle enable for arithmetic this cycle
    bool arith_en = true;
    if (throttle_tier == 1) {
        arith_en = (throttle_phase != 3);
    } else if (throttle_tier == 2) {
        arith_en = ((throttle_phase & 1u) == 0);
    }

    // -------------------------------------------------------------------------
    // 1. Build each tile engine's single shared read-port candidate & DIRECT write candidate
    // -------------------------------------------------------------------------
    struct ReadReq {
        bool valid = false;
        int eng = 0;
        int stream = 0; // 0=wt, 1=act
        uint32_t addr = 0;
        uint32_t row = 0;
        int target = 0; // 0=local, 1=cache, 2=backing_byp, 3=ext_byp
        int bank = 0;
    };
    ReadReq tile_rd[2];
    for (int e = 0; e < 2; ++e) {
        auto& te = tiles[e];
        if (!te.active || te.drain_pending) continue;
        bool want_wt = false;
        if (!te.desc.comp) {
            want_wt = !te.wt_req_done && te.wt_rob.size() < 2;
        } else {
            // Ready/valid latch on COMP refill request channel: once asserted, held until accepted
            if (!te.comp_wt_req_valid && !te.comp_decode_done &&
                (te.comp_avail_bits() < 224u) &&
                (te.comp_seg_count + te.comp_refill.size() < 3) &&
                (te.comp_refill.size() < 2)) {
                te.comp_wt_req_valid = true;
            }
            want_wt = te.comp_wt_req_valid;
        }
        bool want_act = te.desc.gather ? !te.coal_fetch_q.empty()
                                       : (!te.act_req_done && te.act_rob.size() < 4);
        bool want_idx = te.desc.gather && !te.idx_req_done && te.idx_rob.size() < 2;
        bool want[3] = { want_idx, want_act, want_wt }; // stream IDs: 0=idx, 1=act, 2=wt
        // Ring order: act(1) -> idx(0) -> wt(2), starting at act(1) on reset (read_arb_last = 2 -> idx in ring)
        static constexpr int RING[3] = {1, 0, 2};
        int chosen = -1;
        uint32_t line_addr = 0;
        uint32_t row = 0;
        if (te.held_read_stream >= 0) {
            // Ready/valid hold: never drop an already-presented request before acceptance!
            chosen = te.held_read_stream;
            line_addr = te.held_read_addr;
            row = te.held_read_row;
        } else {
            for (int off = 1; off <= 3; ++off) {
                int s = RING[(te.read_arb_last + off) % 3];
                if (want[s]) { chosen = s; break; }
            }
            if (chosen >= 0) {
                if (chosen == 2) {
                    if (!te.desc.comp) {
                        row = te.wt_line_seq[te.wt_seq_idx].first;
                        line_addr = te.wt_line_seq[te.wt_seq_idx].second;
                    } else {
                        row = te.comp_req_seg;
                        line_addr = te.desc.wt + 32u * te.comp_req_seg;
                    }
                } else if (chosen == 1) {
                    if (!te.desc.gather) {
                        row = te.act_line_seq[te.act_seq_idx].first;
                        line_addr = te.act_line_seq[te.act_seq_idx].second;
                    } else {
                        int slot = te.coal_fetch_q.front();
                        row = static_cast<uint32_t>(slot);
                        line_addr = te.coal[slot].line_addr;
                    }
                } else {
                    row = te.idx_req_line;
                    line_addr = te.desc.idx + 32u * te.idx_req_line;
                }
                te.held_read_stream = chosen;
                te.held_read_addr = line_addr;
                te.held_read_row = row;
            }
        }
        if (chosen >= 0) {
            int target = 0;
            if (line_addr < 0x2000u) target = 0;
            else if (!te.desc.bypass) target = 1;
            else if (line_addr < 0x10000u) target = 2;
            else target = 3;
            tile_rd[e] = {true, e, chosen, line_addr, row, target, int((line_addr >> 5) & 1u)};
        }
    }

    // -------------------------------------------------------------------------
    // 2. Arbitrate Local Store (2 single-port banks, clients: 0=e0_rd, 1=e1_rd, 2=e0_wr, 3=e1_wr)
    // -------------------------------------------------------------------------
    struct LocalReq {
        bool valid = false;
        int bank = 0;
        bool is_write = false;
        int eng = 0;
    };
    LocalReq lreqs[4];
    for (int e = 0; e < 2; ++e) {
        if (tile_rd[e].valid && tile_rd[e].target == 0) {
            lreqs[e] = {true, tile_rd[e].bank, false, e};
        }
        auto& te = tiles[e];
        if (te.active && !te.drain_pending && te.direct_wr.valid) {
            lreqs[2 + e] = {true, int((te.direct_wr.out_addr >> 5) & 1u), true, e};
        }
    }
    bool wr_accepted[2] = {false, false};
    bool rd_accepted[2] = {false, false};
    uint32_t rd_ready_cycle[2] = {0, 0};
    bool rd_is_async[2] = {false, false};

    for (int b = 0; b < 2; ++b) {
        int start = (local_bank_rr[b] + 1) % 4;
        for (int off = 0; off < 4; ++off) {
            int c = (start + off) % 4;
            if (lreqs[c].valid && lreqs[c].bank == b) {
                local_bank_rr[b] = c;
                if (lreqs[c].is_write) {
                    wr_accepted[lreqs[c].eng] = true;
                } else {
                    rd_accepted[lreqs[c].eng] = true;
                    rd_ready_cycle[lreqs[c].eng] = cur_cycle + 2;
                }
                break;
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Advance Backing SRAM (single port, 6-cycle service)
    // -------------------------------------------------------------------------
    bool cb_mem_done[2] = {false, false};
    if (backing_sram.busy_rem > 0) {
        backing_sram.busy_rem--;
        if (backing_sram.busy_rem == 0 && backing_sram.active) {
            if (backing_sram.client == 0 || backing_sram.client == 1) {
                cb_mem_done[backing_sram.client] = true;
            }
            backing_sram.active = false;
        }
    }
    if (backing_sram.busy_rem == 0) {
        // Clients: 0=cb0_miss, 1=cb1_miss, 2=e0_byp, 3=e1_byp
        bool bwant[4] = {
            !cache_banks[0].miss_skid.empty() && cache_banks[0].miss_skid.front().line_addr < 0x10000u &&
                cache_banks[0].miss_skid.front().skid_ready_cycle <= cur_cycle,
            !cache_banks[1].miss_skid.empty() && cache_banks[1].miss_skid.front().line_addr < 0x10000u &&
                cache_banks[1].miss_skid.front().skid_ready_cycle <= cur_cycle,
            tile_rd[0].valid && tile_rd[0].target == 2,
            tile_rd[1].valid && tile_rd[1].target == 2
        };
        int start = (backing_sram.arb_rr + 1) % 4;
        for (int off = 0; off < 4; ++off) {
            int c = (start + off) % 4;
            if (bwant[c]) {
                backing_sram.arb_rr = c;
                backing_sram.active = true;
                backing_sram.client = c;
                backing_sram.busy_rem = 6;
                if (c < 2) {
                    backing_sram.miss_req = cache_banks[c].miss_skid.front();
                    cache_banks[c].miss_skid.pop_front();
                    backing_sram.addr = backing_sram.miss_req.line_addr;
                } else {
                    int e = c - 2;
                    rd_accepted[e] = true;
                    rd_ready_cycle[e] = cur_cycle + 7;
                    backing_sram.addr = tile_rd[e].addr;
                    backing_sram.eng = e;
                    backing_sram.stream = tile_rd[e].stream;
                    backing_sram.row = tile_rd[e].row;
                }
                break;
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. Advance Read-Only Cache Banks (2 banks, 64 sets x 4 ways, SRRIP + sticky sharing + sleep)
    // -------------------------------------------------------------------------
    for (int b = 0; b < 2; ++b) {
        auto& cb = cache_banks[b];
        bool bank_active_this_cycle = (cur_cycle <= cb.hit_active_until);

        // First advance any active MSHR
        if (cb.mshr_state == 1) {
            // AGING before FILL: check victim (rrpv==3 && !shared), else age (+1 / clear shared)
            bank_active_this_cycle = true;
            uint32_t set_in_bank = (cb.mshr.line_addr >> 6) & 31u;
            auto& set_ways = cb.sets[set_in_bank];
            int victim = -1;
            for (int w = 0; w < 4; ++w) {
                if (set_ways[w].rrpv == 3 && !set_ways[w].shared) { victim = w; break; }
            }
            if (victim >= 0) {
                cb.mshr.victim_way = victim;
                cb.mshr_state = 3; // FILL next cycle
                cb.mshr_timer = 1;
            } else {
                for (int w = 0; w < 4; ++w) {
                    if (set_ways[w].rrpv < 3) set_ways[w].rrpv++;
                    else if (set_ways[w].shared) set_ways[w].shared = false;
                }
            }
        } else if (cb.mshr_state == 2) {
            // WAIT_MEM
            bank_active_this_cycle = true;
            if (cb_mem_done[b]) {
                uint32_t set_in_bank = (cb.mshr.line_addr >> 6) & 31u;
                auto& set_ways = cb.sets[set_in_bank];
                int victim = -1;
                for (int w = 0; w < 4; ++w) {
                    if (!set_ways[w].valid) { victim = w; break; }
                }
                if (victim < 0) {
                    for (int w = 0; w < 4; ++w) {
                        if (set_ways[w].rrpv == 3 && !set_ways[w].shared) { victim = w; break; }
                    }
                }
                if (victim >= 0) {
                    cb.mshr.victim_way = victim;
                    cb.mshr_state = 3; // FILL (1 cycle!)
                    cb.mshr_timer = 1;
                } else {
                    for (int w = 0; w < 4; ++w) {
                        if (set_ways[w].rrpv < 3) set_ways[w].rrpv++;
                        else if (set_ways[w].shared) set_ways[w].shared = false;
                    }
                    cb.mshr_state = 1; // AGING before FILL
                }
            }
        } else if (cb.mshr_state == 3) {
            // FILL (1 cycle: install line, free MSHR at end of this cycle, ROB ready next cycle = BS_start + 8!)
            bank_active_this_cycle = true;
            cb.mshr_timer--;
            if (cb.mshr_timer == 0) {
                uint32_t set_in_bank = (cb.mshr.line_addr >> 6) & 31u;
                uint32_t tag = (cb.mshr.line_addr >> 11) & 0x1fffu;
                auto& line = cb.sets[set_in_bank][cb.mshr.victim_way];
                line.valid = true;
                line.tag = tag;
                line.rrpv = cb.mshr.gather_origin ? 3 : 2;
                line.owner = static_cast<uint8_t>(cb.mshr.eng);
                line.shared = false;
                complete_rob_line(tiles[cb.mshr.eng], cb.mshr.stream, cb.mshr.row, cb.mshr.line_addr, cur_cycle + 1, *this);
                cb.mshr_state = 0;
            }
        }

        // Check incoming tile read requests targeting Cache Bank b
        bool want_e[2] = {
            tile_rd[0].valid && tile_rd[0].target == 1 && tile_rd[0].bank == b,
            tile_rd[1].valid && tile_rd[1].target == 1 && tile_rd[1].bank == b
        };
        bool any_want = want_e[0] || want_e[1];

        if (cb.mshr_state == 0) {
            if (cb.wake_rem > 0) {
                bank_active_this_cycle = true;
                cb.wake_rem--;
                if (cb.wake_rem == 0) {
                    cb.sleeping = false;
                    cb.idle_cnt = 0;
                }
            } else if (any_want) {
                bank_active_this_cycle = true;
                if (cb.sleeping) {
                    cb.wake_rem = 3; // 4 cycles total wake stall (this cycle + 3 more)
                } else {
                    // Arbitrate between tile 0 and tile 1
                    int start = (cb.arb_rr + 1) & 1;
                    int chosen_e = want_e[start] ? start : (start ^ 1);
                    cb.arb_rr = chosen_e;
                    const auto& req = tile_rd[chosen_e];
                    uint32_t set_in_bank = (req.addr >> 6) & 31u;
                    uint32_t tag = (req.addr >> 11) & 0x1fffu;
                    auto& set_ways = cb.sets[set_in_bank];

                    int hit_way = -1;
                    for (int w = 0; w < 4; ++w) {
                        if (set_ways[w].valid && set_ways[w].tag == tag) {
                            hit_way = w;
                            break;
                        }
                    }

                    rd_accepted[chosen_e] = true;
                    if (hit_way >= 0) {
                        // CACHE HIT!
                        set_ways[hit_way].rrpv = 0;
                        if (set_ways[hit_way].owner != chosen_e) {
                            set_ways[hit_way].shared = true;
                        }
                        rd_ready_cycle[chosen_e] = cur_cycle + 3;
                        cb.hit_active_until = cur_cycle + 2;
                    } else {
                        // CACHE MISS!
                        rd_is_async[chosen_e] = true;
                        CacheMissReq mr;
                        mr.valid = true;
                        mr.line_addr = req.addr;
                        mr.eng = chosen_e;
                        mr.stream = req.stream;
                        mr.row = req.row;
                        mr.gather_origin = (req.stream == 1 && tiles[chosen_e].desc.gather);
                        mr.victim_way = -1;
                        mr.skid_ready_cycle = cur_cycle + 3;
                        cb.mshr = mr;
                        cb.miss_skid.push_back(mr);
                        cb.mshr_state = 2; // WAIT_MEM
                    }
                }
            }
        }

        // Update Cache Bank inactivity counter
        if (bank_active_this_cycle) {
            cb.idle_cnt = 0;
        } else if (!cb.sleeping) {
            cb.idle_cnt++;
            if (cb.idle_cnt >= 20) {
                cb.sleeping = true;
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5. Execute each tile engine's pipeline
    // -------------------------------------------------------------------------
    uint32_t active_lanes_total = 0;

    for (int e = 0; e < 2; ++e) {
        auto& te = tiles[e];

        // If engine not active, handle 1-cycle non-fall-through FIFO presentation then accept
        if (!te.active) {
            if (!te.fifo_presented) {
                if (!te.desc_fifo.empty()) {
                    te.fifo_presented = true;
                }
            } else {
                // Accept presented descriptor at end of this cycle (active starting next cycle)
                // MAC idle ticks on this cycle (cycle 2 -> 4 idle cycles before cycle 6!)
                if (!te.mac_sleeping) {
                    te.mac_idle_cnt++;
                    if (te.mac_idle_cnt >= 16) te.mac_sleeping = true;
                }
                TileDesc d = te.desc_fifo.front();
                te.desc_fifo.pop_front();
                te.fifo_presented = false;
                te.start_desc(d);
            }
            continue;
        }

        // If waiting 1-cycle final drain after last DIRECT write
        if (te.drain_pending) {
            if (!te.mac_sleeping) {
                te.mac_idle_cnt++;
                if (te.mac_idle_cnt >= 16) te.mac_sleeping = true;
            }
            te.drain_pending = false;
            te.active = false;
            continue;
        }

        // Handle DIRECT write completion
        bool direct_stalled = false;
        if (te.direct_wr.valid) {
            if (wr_accepted[e]) {
                write_mem_word(te.direct_wr.out_addr, te.direct_wr.value);
                retire_tile_pixel(e, te.direct_wr.k, te.direct_wr.value, cur_cycle);
                te.direct_wr.valid = false;
            } else {
                direct_stalled = true;
            }
        }

        // Advance MAC S1 (stage 2 executes this cycle!) -> DIRECT write
        bool s1_can_advance = !te.direct_wr.valid;
        if (te.mac_s1.valid && s1_can_advance) {
            if (te.mac_s1.all_zero_pixel) {
                te.direct_acc = 0;
            } else if (te.mac_s1.first_nz) {
                te.direct_acc = static_cast<uint32_t>(te.mac_s1.prod_sum);
            } else {
                te.direct_acc += static_cast<uint32_t>(te.mac_s1.prod_sum);
            }
            if (te.mac_s1.last_beat_of_pixel) {
                te.direct_wr.valid = true;
                te.direct_wr.out_addr = te.mac_s1.out_addr;
                te.direct_wr.value = te.direct_acc;
                te.direct_wr.k = te.mac_s1.k;
                te.direct_wr.pixel = te.mac_s1.pixel;
            }
            te.mac_s1.valid = false;
        }

        // Scanner & MAC S1 issue
        bool mac_busy_this_cycle = false;
        bool mac_can_accept = !te.mac_s1.valid && !direct_stalled;

        // Advance GATHER index inspection BEFORE scanner (registered start-of-cycle asm_fifo & coal state!)
        if (te.desc.gather && !te.ins_done) {
            bool alloc_this_cyc = false;
            for (int k = 0; k < 2 && !te.ins_done; ++k) {
                if (te.asm_fifo.size() >= 16) break;
                uint32_t iline = te.ins_j / 16u;
                const RobLine* il = find_rob_line_wt(te.idx_rob, iline, te.desc.idx + 32u * iline, cur_cycle);
                if (!il) break;
                uint32_t hidx = te.ins_j & 15u;
                uint32_t wval = il->words[hidx >> 1];
                uint16_t raw = static_cast<uint16_t>((hidx & 1u) ? (wval >> 16) : (wval & 0xffffu));

                if (raw == 0xffffu) {
                    te.asm_fifo.push_back({true, -1, 0u, cur_cycle + 1});
                } else {
                    uint32_t off = raw & 0xfffu;
                    uint32_t aaddr = te.desc.act + 4u * (te.ins_r * te.desc.act_row_stride_w + off);
                    uint32_t la = aaddr & ~31u;
                    uint32_t wsel = (aaddr >> 2) & 7u;

                    int match = -1;
                    int free_s = -1;
                    for (int s = 0; s < 4; ++s) {
                        if (te.coal[s].valid && te.coal[s].line_addr == la) {
                            match = s;
                            break;
                        }
                        if (!te.coal[s].valid && free_s < 0) free_s = s;
                    }
                    if (match >= 0) {
                        if (te.coal[match].refcount >= 8) {
                            break;
                        }
                        te.coal[match].refcount++;
                        te.asm_fifo.push_back({false, match, wsel, cur_cycle + 1});
                    } else if (free_s >= 0 && !alloc_this_cyc) {
                        alloc_this_cyc = true;
                        te.coal[free_s] = {};
                        te.coal[free_s].valid = true;
                        te.coal[free_s].req_sent = false;
                        te.coal[free_s].ready = false;
                        te.coal[free_s].line_addr = la;
                        te.coal[free_s].refcount = 1;
                        te.coal_fetch_q.push_back(free_s);
                        te.asm_fifo.push_back({false, free_s, wsel, cur_cycle + 1});
                    } else {
                        break;
                    }
                }
                te.ins_j++;
                te.ins_t++;
                if (te.ins_t == te.desc.k) {
                    te.ins_t = 0;
                    te.ins_c++;
                    if (te.ins_c == te.desc.w) { te.ins_c = 0; te.ins_r++; }
                }
                if (te.ins_j >= te.total_taps) te.ins_done = true;
            }
        }

        // 1-cycle loop-buffer capture commit stall after pixel 0 captures min(k,8) words
        if (te.capture_commit_stall) {
            te.capture_commit_stall = false;
        } else if (te.mac_wake_rem > 0) {
            te.mac_wake_rem--;
            if (te.mac_wake_rem == 0) {
                te.mac_sleeping = false;
                te.mac_idle_cnt = 0;
            }
        } else if (!te.scan_done) {
            // Check if second beat of previous 3/4-lane tap is pending
            if (te.second_beat_pending) {
                if (te.mac_sleeping) {
                    te.mac_wake_rem = 2; // total 3 cycles stall (this cycle + 2 more)
                } else if (arith_en && mac_can_accept) {
                    mac_busy_this_cycle = true;
                    active_lanes_total += te.second_beat_lanes;
                    bool is_last_tap = (te.t + 1 == te.desc.k);
                    MacBeat mb;
                    mb.valid = true;
                    mb.pixel = te.p;
                    mb.out_addr = te.desc.out + 4u * te.p * te.desc.out_stride_w;
                    mb.k = te.desc.k;
                    mb.first_nz = false;
                    mb.last_beat_of_pixel = is_last_tap;
                    mb.all_zero_pixel = false;
                    mb.prod_sum = te.second_beat_sum;
                    te.mac_s1 = mb;
                    te.second_beat_pending = false;

                    // Retire operands when the 2-beat tap completes
                    if (te.desc.gather && !te.asm_fifo.empty()) {
                        AsmEntry ae = te.asm_fifo.front();
                        te.asm_fifo.pop_front();
                        if (!ae.is_zero && ae.slot >= 0) {
                            auto& cs = te.coal[ae.slot];
                            if (cs.refcount > 0) cs.refcount--;
                            if (cs.refcount == 0) cs.valid = false;
                        }
                    }
                    if (te.desc.comp && (!te.desc.reuse || (te.loop_mode == 2 && te.p == 0))) {
                        if (!te.comp_dec_q.empty()) te.comp_dec_q.pop_front();
                    }
                    if (te.desc.reuse && te.loop_mode == 2 && te.p == 0 && te.t + 1 == std::min(te.desc.k, 8u)) {
                        te.capture_commit_stall = true;
                    }

                    // Advance tap cursor
                    te.t++;
                    if (te.t == te.desc.k) {
                        te.t = 0;
                        te.p++;
                        te.c++;
                        if (te.c == te.desc.w) { te.c = 0; te.r++; }
                        te.pixel_had_nz = false;
                        if (te.p == te.total_pixels) te.scan_done = true;
                    }
                }
            } else {
                // Fetch activation operands for tap t (and optional tap t+1) — STRIDED vs GATHER
                auto get_act_word = [&](uint32_t tap_off, uint32_t& out_aw) -> bool {
                    if (!te.desc.gather) {
                        uint32_t aa = te.desc.act + 4u * (te.r * te.desc.act_row_stride_w + te.c * te.desc.k + (te.t + tap_off));
                        const RobLine* al = find_rob_line_act(te.act_rob, te.r, aa & ~31u, cur_cycle);
                        if (!al) return false;
                        out_aw = al->words[(aa >> 2) & 7u];
                        return true;
                    } else {
                        if (tap_off >= te.asm_fifo.size()) return false;
                        const auto& ae = te.asm_fifo[tap_off];
                        if (ae.ready_cycle > cur_cycle) return false;
                        if (ae.is_zero) {
                            out_aw = 0u;
                            return true;
                        }
                        const auto& cs = te.coal[ae.slot];
                        if (!cs.valid || !cs.ready || cs.ready_cycle > cur_cycle) return false;
                        out_aw = cs.words[ae.word_sel];
                        return true;
                    }
                };

                auto consume_act_words = [&](uint32_t count) {
                    if (!te.desc.gather) return;
                    for (uint32_t i = 0; i < count; ++i) {
                        AsmEntry ae = te.asm_fifo.front();
                        te.asm_fifo.pop_front();
                        if (!ae.is_zero && ae.slot >= 0) {
                            auto& cs = te.coal[ae.slot];
                            if (cs.refcount > 0) cs.refcount--;
                            if (cs.refcount == 0) cs.valid = false;
                        }
                    }
                };

                // Fetch weight operand for tap t (from Loop Buffer, DENSE wt_rob, or COMP comp_dec_q)
                auto get_wt_word = [&](uint32_t tap_off, uint32_t& out_ww) -> bool {
                    uint32_t tt = te.t + tap_off;
                    if (te.desc.reuse && tt < 8) {
                        if (te.loop_mode == 1) {
                            out_ww = te.loop_buf[te.loop_slot].words[tt];
                            return true;
                        }
                        // loop_mode == 2 (CAPTURE)
                        if (te.p > 0) {
                            out_ww = te.capture_words[tt];
                            return true;
                        }
                        // Pixel 0 capture!
                        if (!te.desc.comp) {
                            const RobLine* wl = find_rob_line_wt(te.wt_rob, 0x80000000u, te.desc.wt, cur_cycle);
                            if (wl) {
                                out_ww = wl->words[tt];
                                return true;
                            }
                            return false;
                        } else {
                            if (tap_off < te.comp_dec_q.size() && te.comp_dec_q[tap_off].ready_cycle <= cur_cycle) {
                                out_ww = te.comp_dec_q[tap_off].word;
                                return true;
                            }
                            return false;
                        }
                    }
                    // Non-reuse OR DENSE reuse tail (tt >= 8)
                    if (!te.desc.comp) {
                        uint32_t wt_tag, wt_la, wt_widx;
                        if (te.desc.reuse) {
                            wt_tag = te.p;
                            wt_la = te.desc.wt + 32u;
                            wt_widx = tt - 8u;
                        } else {
                            uint32_t jj = te.p * te.desc.k + tt;
                            wt_tag = jj / 8u;
                            wt_la = te.desc.wt + 32u * wt_tag;
                            wt_widx = jj & 7u;
                        }
                        const RobLine* wl = find_rob_line_wt(te.wt_rob, wt_tag, wt_la, cur_cycle);
                        if (wl) {
                            out_ww = wl->words[wt_widx];
                            return true;
                        }
                        return false;
                    } else {
                        if (tap_off < te.comp_dec_q.size() && te.comp_dec_q[tap_off].ready_cycle <= cur_cycle) {
                            out_ww = te.comp_dec_q[tap_off].word;
                            return true;
                        }
                        return false;
                    }
                };

                auto consume_wt_words = [&](uint32_t count, bool has_second_beat = false) {
                    if (te.desc.reuse && te.loop_mode == 2 && te.p == 0) {
                        for (uint32_t i = 0; i < count; ++i) {
                            uint32_t tt = te.t + i;
                            if (tt < 8) {
                                uint32_t ww = 0;
                                if (!te.desc.comp) {
                                    const RobLine* wl = find_rob_line_wt(te.wt_rob, 0x80000000u, te.desc.wt, cur_cycle);
                                    if (wl) ww = wl->words[tt];
                                } else {
                                    ww = te.comp_dec_q.front().word;
                                    if (!has_second_beat) te.comp_dec_q.pop_front();
                                }
                                te.capture_words[tt] = ww;
                                te.capture_count = std::max(te.capture_count, tt + 1);
                            }
                        }
                        // Commit captured kernel once all min(k,8) words are captured
                        uint32_t need_cap = std::min(te.desc.k, 8u);
                        if (te.capture_count == need_cap && !te.capture_committed) {
                            te.capture_committed = true;
                            if (!has_second_beat) te.capture_commit_stall = true;
                            if (te.loop_slot < 0 && (!te.desc.comp || !te.capture_saw_reload)) {
                                int slot = -1;
                                for (int s = 0; s < 4; ++s) {
                                    if (!te.loop_buf[s].valid) { slot = s; break; }
                                }
                                if (slot < 0) {
                                    slot = 0;
                                    for (int s = 1; s < 4; ++s) {
                                        if (te.loop_buf[s].last_used < te.loop_buf[slot].last_used) slot = s;
                                    }
                                }
                                auto& ls = te.loop_buf[slot];
                                ls.valid = true;
                                ls.wt = te.desc.wt;
                                ls.k = te.desc.k;
                                ls.comp = te.desc.comp;
                                ls.epoch = te.desc.comp ? te.start_epoch : 0u;
                                ls.last_used = ++te.lb_use_seq;
                                ls.words = te.capture_words;
                                te.loop_slot = slot;
                            }
                        }
                    } else if (te.desc.comp && !te.desc.reuse && !has_second_beat) {
                        for (uint32_t i = 0; i < count; ++i) te.comp_dec_q.pop_front();
                    }
                };

                uint32_t aw0 = 0, ww0 = 0;
                if (get_act_word(0, aw0) && get_wt_word(0, ww0)) {
                    uint32_t mask0 = lane_active_mask(aw0, ww0);

                    if (mask0 == 0) {
                        // Zero tap! Try to skip 2 taps within the same pixel
                        bool skip2 = false;
                        if (te.t + 1 < te.desc.k) {
                            uint32_t aw1 = 0, ww1 = 0;
                            if (get_act_word(1, aw1) && get_wt_word(1, ww1)) {
                                if (lane_active_mask(aw1, ww1) == 0) {
                                    skip2 = true;
                                }
                            }
                        }
                        uint32_t step = skip2 ? 2u : 1u;
                        bool finishes_pixel = (te.t + step == te.desc.k);
                        if (!finishes_pixel || mac_can_accept) {
                            consume_act_words(step);
                            consume_wt_words(step);
                            if (finishes_pixel) {
                                MacBeat mb;
                                mb.valid = true;
                                mb.pixel = te.p;
                                mb.out_addr = te.desc.out + 4u * te.p * te.desc.out_stride_w;
                                mb.k = te.desc.k;
                                mb.first_nz = false;
                                mb.last_beat_of_pixel = true;
                                mb.all_zero_pixel = !te.pixel_had_nz;
                                mb.prod_sum = 0;
                                te.mac_s1 = mb;
                            }
                            te.t += step;
                            if (te.t == te.desc.k) {
                                te.t = 0;
                                te.p++;
                                te.c++;
                                if (te.c == te.desc.w) { te.c = 0; te.r++; }
                                te.pixel_had_nz = false;
                                if (te.p == te.total_pixels) te.scan_done = true;
                            }
                        }
                    } else {
                        // Nonzero tap!
                        if (te.mac_sleeping) {
                            te.mac_wake_rem = 2; // 3 cycles total wake penalty
                        } else if (arith_en && mac_can_accept) {
                            int32_t s1, s2;
                            uint32_t l1, l2;
                            compute_beats(aw0, ww0, s1, l1, s2, l2);
                            if (l2 == 0) consume_act_words(1);
                            consume_wt_words(1, l2 > 0);
                            mac_busy_this_cycle = true;
                            active_lanes_total += l1;
                            bool first_nz = !te.pixel_had_nz;
                            te.pixel_had_nz = true;
                            if (l2 > 0) {
                                MacBeat mb;
                                mb.valid = true;
                                mb.pixel = te.p;
                                mb.out_addr = te.desc.out + 4u * te.p * te.desc.out_stride_w;
                                mb.k = te.desc.k;
                                mb.first_nz = first_nz;
                                mb.last_beat_of_pixel = false;
                                mb.all_zero_pixel = false;
                                mb.prod_sum = s1;
                                te.mac_s1 = mb;
                                te.second_beat_pending = true;
                                te.second_beat_sum = s2;
                                te.second_beat_lanes = l2;
                            } else {
                                bool is_last_tap = (te.t + 1 == te.desc.k);
                                MacBeat mb;
                                mb.valid = true;
                                mb.pixel = te.p;
                                mb.out_addr = te.desc.out + 4u * te.p * te.desc.out_stride_w;
                                mb.k = te.desc.k;
                                mb.first_nz = first_nz;
                                mb.last_beat_of_pixel = is_last_tap;
                                mb.all_zero_pixel = false;
                                mb.prod_sum = s1;
                                te.mac_s1 = mb;

                                te.t++;
                                if (te.t == te.desc.k) {
                                    te.t = 0;
                                    te.p++;
                                    te.c++;
                                    if (te.c == te.desc.w) { te.c = 0; te.r++; }
                                    te.pixel_had_nz = false;
                                    if (te.p == te.total_pixels) te.scan_done = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Retire consumed idx_rob head lines
        if (!te.idx_rob.empty()) {
            if (te.ins_done) {
                while (!te.idx_rob.empty() && te.idx_rob.front().ready && te.idx_rob.front().ready_cycle <= cur_cycle) {
                    te.idx_rob.pop_front();
                }
            } else {
                uint32_t next_iline = te.ins_j / 16u;
                while (!te.idx_rob.empty() && te.idx_rob.front().ready &&
                       te.idx_rob.front().row < next_iline &&
                       te.idx_rob.front().ready_cycle <= cur_cycle) {
                    te.idx_rob.pop_front();
                }
            }
        }

        // Advance COMP decoder & background palette write pipeline
        if (te.desc.comp && te.loop_mode != 1) {
            auto consume_and_rotate = [&](uint32_t nbits) {
                te.comp_bit_pos += nbits;
                te.comp_aligned_cross = false;
                while (te.comp_bit_pos >= 256u) {
                    te.comp_bit_pos -= 256u;
                    te.comp_seg_head = (te.comp_seg_head + 1u) % 3u;
                    te.comp_seg_count--;
                }
            };
            // Check if reading nbits straddles the 256-bit segment boundary; if so, spend 1 cycle aligning first!
            auto check_straddle_align = [&](uint32_t nbits) -> bool {
                if (te.comp_bit_pos + nbits > 256u && !te.comp_aligned_cross) {
                    te.comp_aligned_cross = true;
                    return true; // spent this cycle aligning
                }
                return false;
            };

            // 1. Decode step (runs on segments already in circular buffer BEFORE new refill arrives this cycle!)
            const uint32_t dec_q_sz = static_cast<uint32_t>(te.comp_dec_q.size());
            if (!te.comp_decode_done) {
                if (te.comp_zrun_rem > 0) {
                    // Emit up to 2 zero vectors per cycle into 4-word decoded queue
                    uint32_t space = (dec_q_sz < 4u) ? (4u - dec_q_sz) : 0u;
                    uint32_t n = std::min({2u, te.comp_zrun_rem, space});
                    for (uint32_t i = 0; i < n; ++i) {
                        te.comp_dec_q.push_back({0u, cur_cycle + 1});
                    }
                    te.comp_zrun_rem -= n;
                    te.comp_rem_vecs -= n;
                    if (te.comp_rem_vecs == 0) te.comp_decode_done = true;
                } else if (te.comp_sbm_active) {
                    // Unpack up to 2 sparse bytes per cycle (whole packet already consumed at SBM4 header!)
                    uint32_t n = std::min(2u, te.comp_sbm_rem_bytes);
                    bool last_chunk = (n == te.comp_sbm_rem_bytes);
                    if (!last_chunk || dec_q_sz < 4) {
                        te.comp_sbm_rem_bytes -= n;
                        if (te.comp_sbm_rem_bytes == 0) {
                            te.comp_sbm_active = false;
                            te.comp_dec_q.push_back({te.comp_sbm_word, cur_cycle + 1});
                            te.comp_rem_vecs--;
                            if (te.comp_rem_vecs == 0) te.comp_decode_done = true;
                        }
                    }
                } else if (te.comp_rem_vecs > 0 && te.comp_avail_bits() >= 2u) {
                    uint32_t tag = te.comp_peek_bits(0, 2);
                    if (tag == 0) {
                        // DENSE4: 34 bits
                        if (te.comp_avail_bits() >= 34u && dec_q_sz < 4) {
                            if (!check_straddle_align(34u)) {
                                uint32_t w = 0;
                                for (int i = 0; i < 4; ++i) w |= (te.comp_peek_bits(2u + 8u * i, 8) << (8 * i));
                                consume_and_rotate(34u);
                                te.comp_dec_q.push_back({w, cur_cycle + 1});
                                te.comp_rem_vecs--;
                                if (te.comp_rem_vecs == 0) te.comp_decode_done = true;
                            }
                        }
                    } else if (tag == 1) {
                        // ZRUN: 6 bits; emits up to 2 zeros in SAME cycle!
                        if (te.comp_avail_bits() >= 6u && dec_q_sz < 4) {
                            if (!check_straddle_align(6u)) {
                                uint32_t run = te.comp_peek_bits(2, 4) + 1u;
                                consume_and_rotate(6u);
                                uint32_t eff = std::min(run, te.comp_rem_vecs);
                                uint32_t space = (dec_q_sz < 4u) ? (4u - dec_q_sz) : 0u;
                                uint32_t n = std::min({2u, eff, space});
                                for (uint32_t i = 0; i < n; ++i) {
                                    te.comp_dec_q.push_back({0u, cur_cycle + 1});
                                }
                                te.comp_zrun_rem = eff - n;
                                te.comp_rem_vecs -= n;
                                if (te.comp_rem_vecs == 0) te.comp_decode_done = true;
                            }
                        }
                    } else if (tag == 2) {
                        // PAL4 (bit2==0, 19 bits) or PAL_RELOAD (bit2==1, 39 bits)
                        if (te.comp_avail_bits() >= 3u) {
                            uint32_t is_rel = te.comp_peek_bits(2, 1);
                            if (is_rel) {
                                if (te.comp_avail_bits() >= 39u && !te.pal_wr_active && dec_q_sz < 4) {
                                    if (!check_straddle_align(39u)) {
                                        uint32_t base = te.comp_peek_bits(3, 4);
                                        te.pal_wr_active = true;
                                        te.pal_wr_base = base;
                                        te.pal_wr_phase = 0;
                                        for (int j = 0; j < 4; ++j) {
                                            te.pal_wr_vals[j] = static_cast<int8_t>(te.comp_peek_bits(7u + 8u * j, 8));
                                            te.pal_busy[(base + j) & 15u] = true;
                                        }
                                        consume_and_rotate(39u);
                                        te.epoch = (te.epoch + 1u) & 15u;
                                        te.capture_saw_reload = true;
                                    }
                                }
                            } else {
                                if (te.comp_avail_bits() >= 19u && dec_q_sz < 4) {
                                    uint32_t idx[4];
                                    bool any_busy = false;
                                    for (int j = 0; j < 4; ++j) {
                                        idx[j] = te.comp_peek_bits(3u + 4u * j, 4);
                                        if (te.pal_busy[idx[j]]) any_busy = true;
                                    }
                                    if (!any_busy) {
                                        if (!check_straddle_align(19u)) {
                                            consume_and_rotate(19u);
                                            uint32_t w = 0;
                                            for (int j = 0; j < 4; ++j) {
                                                w |= (static_cast<uint32_t>(static_cast<uint8_t>(te.palette[idx[j]])) << (8 * j));
                                            }
                                            te.comp_dec_q.push_back({w, cur_cycle + 1});
                                            te.comp_rem_vecs--;
                                            if (te.comp_rem_vecs == 0) te.comp_decode_done = true;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // SBM4 (tag == 3): 6-bit header + 8*pop bytes (check whole packet straddle at start!)
                        if (te.comp_avail_bits() >= 6u) {
                            uint32_t mask = te.comp_peek_bits(2, 4);
                            uint32_t pop = static_cast<uint32_t>(__builtin_popcount(mask));
                            uint32_t pkt_bits = 6u + 8u * pop;
                            if (te.comp_avail_bits() >= pkt_bits && dec_q_sz < 4) {
                                if (pop == 0) {
                                    if (!check_straddle_align(6u)) {
                                        consume_and_rotate(6u);
                                        te.comp_dec_q.push_back({0u, cur_cycle + 1});
                                        te.comp_rem_vecs--;
                                        if (te.comp_rem_vecs == 0) te.comp_decode_done = true;
                                    }
                                } else {
                                    if (!check_straddle_align(pkt_bits)) {
                                        uint32_t w = 0;
                                        uint32_t bi = 0;
                                        for (int lane = 0; lane < 4; ++lane) {
                                            if ((mask >> lane) & 1u) {
                                                w |= (te.comp_peek_bits(6u + 8u * bi, 8) << (8 * lane));
                                                bi++;
                                            }
                                        }
                                        consume_and_rotate(pkt_bits);
                                        te.comp_sbm_active = true;
                                        te.comp_sbm_mask = mask;
                                        te.comp_sbm_lane_cur = 0;
                                        te.comp_sbm_rem_bytes = pop;
                                        te.comp_sbm_word = w;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 2. Transfer head of 2-slot refill buffer into 3-segment circular buffer (in-order!)
            if (!te.comp_refill.empty() && te.comp_refill.front().ready &&
                te.comp_refill.front().ready_cycle <= cur_cycle && te.comp_seg_count < 3) {
                uint32_t tail = (te.comp_seg_head + te.comp_seg_count) % 3u;
                te.comp_segs[tail] = te.comp_refill.front().bytes;
                te.comp_seg_count++;
                te.comp_refill.pop_front();
            }
        }

        // Advance background palette write pipeline (2 bytes/cycle over 2 cycles)
        // Note: pal_wr started on cur_cycle doesn't write until NEXT cycle!
        // Use pal_wr_phase: 0 = just launched this cycle -> move to 1; 1 = write bytes 0,1; 2 = write bytes 2,3 & finish!
        if (te.pal_wr_active) {
            if (te.pal_wr_phase == 0) {
                te.pal_wr_phase = 1;
            } else if (te.pal_wr_phase == 1) {
                te.palette[(te.pal_wr_base + 0) & 15u] = te.pal_wr_vals[0];
                te.palette[(te.pal_wr_base + 1) & 15u] = te.pal_wr_vals[1];
                te.pal_busy[(te.pal_wr_base + 0) & 15u] = false;
                te.pal_busy[(te.pal_wr_base + 1) & 15u] = false;
                te.pal_wr_phase = 2;
            } else {
                te.palette[(te.pal_wr_base + 2) & 15u] = te.pal_wr_vals[2];
                te.palette[(te.pal_wr_base + 3) & 15u] = te.pal_wr_vals[3];
                te.pal_busy[(te.pal_wr_base + 2) & 15u] = false;
                te.pal_busy[(te.pal_wr_base + 3) & 15u] = false;
                te.pal_wr_active = false;
                te.pal_wr_phase = 0;
            }
        }

        // Update MAC inactivity counter
        if (mac_busy_this_cycle) {
            te.mac_idle_cnt = 0;
        } else if (!te.mac_sleeping) {
            te.mac_idle_cnt++;
            if (te.mac_idle_cnt >= 16) {
                te.mac_sleeping = true;
            }
        }

        // Retire consumed ROB head lines
        if (!te.act_rob.empty()) {
            if (te.scan_done) {
                while (!te.act_rob.empty() && te.act_rob.front().ready) te.act_rob.pop_front();
            } else {
                uint32_t next_act_line = (te.desc.act + 4u * (te.r * te.desc.act_row_stride_w + te.c * te.desc.k + te.t)) & ~31u;
                while (!te.act_rob.empty() && te.act_rob.front().ready &&
                       (te.act_rob.front().row < te.r ||
                        (te.act_rob.front().row == te.r && te.act_rob.front().line_addr != next_act_line)) &&
                       te.act_rob.front().ready_cycle <= cur_cycle) {
                    te.act_rob.pop_front();
                }
            }
        }
        // For DENSE wt:
        if (!te.wt_rob.empty()) {
            if (te.scan_done) {
                while (!te.wt_rob.empty() && te.wt_rob.front().ready) te.wt_rob.pop_front();
            } else if (!te.desc.reuse) {
                uint32_t next_wt_tag = (te.p * te.desc.k + te.t) / 8u;
                while (!te.wt_rob.empty() && te.wt_rob.front().ready &&
                       te.wt_rob.front().row < next_wt_tag &&
                       te.wt_rob.front().ready_cycle <= cur_cycle) {
                    te.wt_rob.pop_front();
                }
            } else {
                // Reuse DENSE: retire capture line 0 (tag 0x80000000) once pixel 0 done or t>=8,
                // and retire tail line (tag px) once te.p > px!
                while (!te.wt_rob.empty() && te.wt_rob.front().ready &&
                       te.wt_rob.front().ready_cycle <= cur_cycle) {
                    uint32_t tag = te.wt_rob.front().row;
                    if (tag == 0x80000000u) {
                        if (te.p > 0 || te.t >= 8) te.wt_rob.pop_front();
                        else break;
                    } else if (tag < te.p) {
                        te.wt_rob.pop_front();
                    } else {
                        break;
                    }
                }
            }
        }

        // Commit accepted read into ROB / COMP refill buffer / GATHER coal or idx_rob
        if (rd_accepted[e]) {
            const auto& r = tile_rd[e];
            // Map stream ID (1=act->0, 0=idx->1, 2=wt->2) back to ring index
            te.read_arb_last = (r.stream == 1) ? 0 : ((r.stream == 0) ? 1 : 2);
            te.held_read_stream = -1;
            if (r.stream == 2 && te.desc.comp) {
                CompRefillEntry ce;
                ce.valid = true;
                ce.seg_idx = r.row;
                ce.line_addr = r.addr;
                if (rd_is_async[e]) {
                    ce.ready = false;
                    ce.ready_cycle = 0;
                } else {
                    ce.ready = true;
                    ce.ready_cycle = rd_ready_cycle[e];
                    std::memcpy(ce.bytes.data(), mem.data() + r.addr, 32);
                }
                te.comp_refill.push_back(ce);
                te.comp_req_seg++;
                te.comp_wt_req_valid = false;
            } else if (r.stream == 1 && te.desc.gather) {
                int slot = static_cast<int>(r.row);
                te.coal_fetch_q.pop_front();
                te.coal[slot].req_sent = true;
                if (rd_is_async[e]) {
                    te.coal[slot].ready = false;
                    te.coal[slot].ready_cycle = 0;
                } else {
                    te.coal[slot].ready = true;
                    te.coal[slot].ready_cycle = rd_ready_cycle[e];
                    for (int i = 0; i < 8; ++i) te.coal[slot].words[i] = read_mem_word(r.addr + 4u * i);
                }
            } else {
                RobLine rl;
                rl.valid = true;
                rl.line_addr = r.addr;
                rl.row = r.row;
                if (rd_is_async[e]) {
                    rl.ready = false;
                    rl.ready_cycle = 0;
                } else {
                    rl.ready = true;
                    rl.ready_cycle = rd_ready_cycle[e];
                    for (int i = 0; i < 8; ++i) rl.words[i] = read_mem_word(r.addr + 4u * i);
                }
                if (r.stream == 2) {
                    te.wt_rob.push_back(rl);
                    te.wt_seq_idx++;
                    if (te.wt_seq_idx >= te.wt_line_seq.size()) te.wt_req_done = true;
                } else if (r.stream == 1) {
                    te.act_rob.push_back(rl);
                    te.act_seq_idx++;
                    if (te.act_seq_idx >= te.act_line_seq.size()) {
                        te.act_req_done = true;
                    }
                } else {
                    te.idx_rob.push_back(rl);
                    te.idx_req_line++;
                    if (te.idx_req_line >= te.idx_total_lines) te.idx_req_done = true;
                }
            }
        }

        // Check descriptor completion: enter 1-cycle drain after last DIRECT write & all reads drained!
        if (!te.is_draining(cur_cycle)) {
            te.drain_pending = true;
        }
    }

    // 3. Update activity accumulator and hysteretic throttle tiers
    int32_t next_acc = int32_t(act_acc) + int32_t(active_lanes_total) - 2;
    if (next_acc < 0) next_acc = 0;
    if (next_acc > 1023) next_acc = 1023;
    act_acc = static_cast<uint32_t>(next_acc);

    if (throttle_tier == 0) {
        if (act_acc >= 320) throttle_tier = 2;
        else if (act_acc >= 192) throttle_tier = 1;
    } else if (throttle_tier == 1) {
        if (act_acc >= 320) throttle_tier = 2;
        else if (act_acc <= 128) throttle_tier = 0;
    } else {
        if (act_acc <= 128) throttle_tier = 0;
        else if (act_acc <= 192) throttle_tier = 1;
    }
    throttle_phase = (throttle_phase + 1u) & 3u;
}

uint32_t DeviceModel::run() {
    while (cur_cycle < max_cycles) {
        step_cycle();
        bool all_done = true;
        for (int e = 0; e < 2; ++e) {
            if (tiles[e].active || !tiles[e].desc_fifo.empty()) all_done = false;
        }
        if (!dma_fifo.empty() || backing_sram.busy_rem > 0) all_done = false;
        if (all_done) {
            status = 1;
            total_cycles = cur_cycle;
            return total_cycles;
        }
    }
    status = 2;
    total_cycles = cur_cycle;
    return total_cycles;
}
