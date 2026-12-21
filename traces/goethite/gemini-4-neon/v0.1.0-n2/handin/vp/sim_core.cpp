#include "sim_core.h"
#include <algorithm>
#include <cstring>

namespace dvp {

namespace {
inline u32 load_u32(const u8* p) {
    return u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24);
}
inline u16 load_u16(const u8* p) {
    return u16(p[0]) | (u16(p[1]) << 8);
}
inline i8 sign_byte(u32 word, int lane) {
    return static_cast<i8>((word >> (8 * lane)) & 0xffu);
}

// Compute active lane pairs and split into 1 or 2 beats (up to 2 nonzero lane pairs per beat)
struct TapEval {
    u8 active_cnt = 0; // 0..4
    u8 beat0_lanes = 0;
    u8 beat1_lanes = 0;
    i32 beat0_sum = 0;
    i32 beat1_sum = 0;
};

inline TapEval eval_tap(u32 act_w, u32 wt_w) {
    TapEval res{};
    for (int lane = 0; lane < 4; ++lane) {
        i8 a = sign_byte(act_w, lane);
        i8 w = sign_byte(wt_w, lane);
        if (a != 0 && w != 0) {
            i32 prod = i32(a) * i32(w);
            if (res.active_cnt < 2) {
                res.beat0_sum += prod;
                res.beat0_lanes++;
            } else {
                res.beat1_sum += prod;
                res.beat1_lanes++;
            }
            res.active_cnt++;
        }
    }
    return res;
}

// Read N bits from 3-segment circular buffer starting at bit_pos (0..255 in seg_head)
inline u32 comp_peek_bits(const CompState& cs, u32 bit_off, u32 nbits) {
    u32 val = 0;
    for (u32 i = 0; i < nbits; ++i) {
        u32 b = bit_off + i;
        u32 seg_idx = (cs.seg_head + (b >> 8)) % 3u;
        u32 in_seg = b & 255u;
        u8 byte = cs.seg_data[seg_idx][in_seg >> 3];
        u32 bit = (byte >> (in_seg & 7u)) & 1u;
        val |= (bit << i);
    }
    return val;
}

inline u32 comp_avail_bits(const CompState& cs) {
    if (cs.seg_count == 0) return 0;
    return u32(cs.seg_count) * 256u - u32(cs.bit_pos);
}

inline void comp_consume_bits(CompState& cs, u32 nbits) {
    cs.bit_pos = static_cast<u16>(cs.bit_pos + nbits);
    while (cs.bit_pos >= 256u) {
        cs.bit_pos -= 256u;
        cs.seg_valid[cs.seg_head] = false;
        cs.seg_head = static_cast<u8>((cs.seg_head + 1u) % 3u);
        if (cs.seg_count > 0) cs.seg_count--;
    }
    cs.align_done = false;
}
} // namespace

SimCore::SimCore() : mem(MEM_SIZE, 0) {
    reset();
}

void SimCore::reset() {
    std::fill(mem.begin(), mem.end(), 0);
    status = 0;
    total_cycles = 0;
    ckpts.clear();

    for (u8 e = 0; e < 2; ++e) {
        tiles[e] = TileEngine{};
        tiles[e].id = e;
        tiles[e].palette = RESET_PALETTE;
        tiles[e].epoch = 0;
    }
    dma = DmaEngine{};
    local_banks = {};
    local_rd_pipe.clear();
    backing_resp_valid = false;
    backing_wr_drain = false;
    for (auto& set : cache_sets) {
        for (auto& way : set) way = CacheWay{};
    }
    cache_banks = {};
    backing = BackingSram{};

    acc_banks = {};
    acc_s2 = {};
    pending_drain_mask = 0;
    acc_fifo.clear();
    urgency = false;
    acc_admit_phase = 0;
    acc_comp_rr = 0;
    scrub_cursor = 0;
    scrub_interval_cnt = 0;
    scrub_defer_cnt = 0;
    scrub_busy_timer = 0;
    scrub_busy_bank = 0;
    scrub_busy_row = 0;
    scrub_busy_dirty = false;
    scrub_preempt = false;
    scrub_pending = false;

    chain = {};
    vec_busy = false;
    vec_timer = 0;
    vec_eng = 0;
    vec_buf = ChainBuf{};
    vec_rr = 0;
    wr_skid.clear();

    ext_banks = {};
    ext_q = {};
    ext_bus_timer = 0;
    ext_bus_is_write = false;
    ext_turnaround_timer = 0;
    ext_wr_drain = false;
    ext_rd_rr = 0;
    ext_wr_rr = 0;

    activity = 0;
    throttle_tier = 0;
    throttle_phase = 0;
    cur_cycle = 0;
}

void SimCore::write_mem(u32 addr, const u8* data, u32 len) {
    std::memcpy(mem.data() + addr, data, len);
}

void SimCore::push_tile_desc(u8 eng, const u8* data) {
    TileDesc d{};
    d.act = load_u32(data + 0x00);
    d.wt = load_u32(data + 0x04);
    d.idx = load_u32(data + 0x08);
    d.out = load_u32(data + 0x0c);
    u32 w4 = load_u32(data + 0x10);
    d.h = static_cast<u8>((w4 >> 24) & 0xffu);
    d.w = static_cast<u8>((w4 >> 16) & 0xffu);
    d.k = static_cast<u8>((w4 >> 8) & 0xffu);
    d.ch_grp = static_cast<u8>(w4 & 0xffu);
    u32 w5 = load_u32(data + 0x14);
    d.out_stride_w = static_cast<u16>((w5 >> 16) & 0xffffu);
    d.act_row_stride_w = static_cast<u16>(w5 & 0xffffu);
    u32 w6 = load_u32(data + 0x18);
    d.comp = (w6 & 1u) != 0;
    d.gather = (w6 & 2u) != 0;
    d.reuse = (w6 & 4u) != 0;
    d.bypass = (w6 & 8u) != 0;
    d.direct = (w6 & 16u) != 0;
    d.post = static_cast<u8>((w6 >> 5) & 3u);
    tiles[eng].fifo.push_back(d);
}

void SimCore::push_dma_desc(const u8* data) {
    DmaDesc d{};
    d.src = load_u32(data + 0x00);
    d.dst = load_u32(data + 0x04);
    u32 w2 = load_u32(data + 0x08);
    d.rows = static_cast<u16>((w2 >> 16) & 0xffffu);
    d.lines_per_row = static_cast<u16>(w2 & 0xffffu);
    u32 w3 = load_u32(data + 0x0c);
    d.dst_row_stride_lines = static_cast<u16>((w3 >> 16) & 0xffffu);
    d.src_row_stride_lines = static_cast<u16>(w3 & 0xffffu);
    dma.fifo.push_back(d);
}

u32 SimCore::read_word(u32 addr) const {
    return load_u32(mem.data() + addr);
}

void SimCore::write_word(u32 addr, u32 val) {
    mem[addr + 0] = static_cast<u8>(val & 0xffu);
    mem[addr + 1] = static_cast<u8>((val >> 8) & 0xffu);
    mem[addr + 2] = static_cast<u8>((val >> 16) & 0xffu);
    mem[addr + 3] = static_cast<u8>((val >> 24) & 0xffu);
}

void SimCore::read_line(u32 line_addr, std::array<u8, 32>& out) const {
    std::memcpy(out.data(), mem.data() + (line_addr & ~31u), 32);
}

void SimCore::write_line_masked(u32 line_addr, u8 word_mask, const std::array<u32, 8>& words) {
    u32 base = line_addr & ~31u;
    for (u32 w = 0; w < 8; ++w) {
        if (word_mask & (1u << w)) {
            write_word(base + 4u * w, words[w]);
        }
    }
}

void SimCore::record_ckpt(u8 eng, u32 count, u32 crc_val) {
    u32& last_cyc = (eng < 2) ? tiles[eng].last_ckpt_cycle : dma.last_ckpt_cycle;
    u32& ccnt = (eng < 2) ? tiles[eng].ckpt_count : dma.ckpt_count;
    u32 mult = count / 128u;
    if (mult > ccnt) {
        ccnt = mult;
        CkptRecord rec{};
        rec.eng = eng;
        rec.idx = mult;
        rec.delta_cycles = cur_cycle - last_cyc;
        rec.crc32 = crc_val;
        last_cyc = cur_cycle;
        if (ckpts.size() < MAX_CKPTS) {
            ckpts.push_back(rec);
        }
    }
}

void SimCore::retire_tile_pixel(u8 eng, u32 val, u8 k) {
    auto& te = tiles[eng];
    te.crc_state = crc32_update_word(te.crc_state, val);
    te.crc_any = true;
    te.retired_ops += k;
    u32 crc_now = crc32_finalize(te.crc_state, te.crc_any);
    record_ckpt(eng, te.retired_ops, crc_now);
}

void SimCore::retire_dma_line(const std::array<u8, 32>& line) {
    for (u32 i = 0; i < 32; ++i) {
        dma.crc_state = crc32_update_byte(dma.crc_state, line[i]);
    }
    dma.crc_any = true;
    dma.retired_words += 8u;
    u32 crc_now = crc32_finalize(dma.crc_state, dma.crc_any);
    record_ckpt(2, dma.retired_words, crc_now);
}

void SimCore::deliver_read_resp(const MemResp& resp) {
    if (resp.kind == REQ_DMA_RD) {
        if (resp.slot < 8u && dma.stage[resp.slot].valid) {
            dma.stage[resp.slot].data = resp.data;
            dma.stage[resp.slot].ready = true;
        }
        return;
    }
    auto& te = tiles[resp.eng];
    if (resp.kind == REQ_TILE_ACT) {
        if (te.cur.gather) {
            auto& cs = te.coal[resp.slot];
            if (cs.valid) {
                cs.data = resp.data;
                cs.ready = true;
            }
        } else {
            auto& entry = te.act_rob[resp.slot];
            if (entry.valid) {
                entry.data = resp.data;
                entry.ready = true;
            }
        }
    } else if (resp.kind == REQ_TILE_WT) {
        auto& entry = te.wt_rob[resp.slot];
        if (entry.valid) {
            entry.data = resp.data;
            entry.ready = true;
        }
    } else if (resp.kind == REQ_TILE_IDX) {
        auto& entry = te.idx_rob[resp.slot];
        if (entry.valid) {
            entry.data = resp.data;
            entry.ready = true;
        }
    } else if (resp.kind == REQ_TILE_COMP) {
        auto& rf = te.comp.refill[resp.slot];
        if (rf.valid) {
            rf.data = resp.data;
            rf.ready = true;
        }
    }
}

bool SimCore::is_quiescent() const {
    for (u8 e = 0; e < 2; ++e) {
        const auto& te = tiles[e];
        if (!te.fifo.empty() || te.desc_active || te.desc_offered) return false;
        if (te.mac_s1.valid || te.mac_s2.valid || te.dir_wr_valid) return false;
        if (!te.acc_skid.empty()) return false;
        if (chain[e].active) return false;
    }
    if (!dma.fifo.empty() || dma.desc_active || dma.stage_count > 0) return false;
    for (const auto& cb : cache_banks) {
        if (cb.miss.busy || cb.hit_pend || cb.hit_s1_valid || cb.miss_resp_valid || !cb.miss_skid.empty()) return false;
    }
    if (backing.busy || backing_resp_valid || backing_wr_drain) return false;
    if (!local_rd_pipe.empty()) return false;
    for (const auto& s2 : acc_s2) {
        if (s2.valid) return false;
    }
    if (!acc_fifo.empty() || vec_busy || !wr_skid.empty()) return false;
    if (ext_bus_timer > 0 || ext_turnaround_timer > 0) return false;
    for (const auto& eb : ext_banks) {
        if (eb.busy_timer > 0) return false;
    }
    for (const auto& tx : ext_q) {
        if (tx.valid) return false;
    }
    return true;
}

void SimCore::run_until_done() {
    cur_cycle = 0;
    status = 0;
    while (cur_cycle < max_cycles) {
        ++cur_cycle;
        tick();
        if (is_quiescent()) {
            status = 1; // done
            total_cycles = cur_cycle;
            return;
        }
    }
    status = 2; // timeout
    total_cycles = max_cycles;
}

// Helper: start a tile descriptor's stream state
static void init_tile_stream(TileEngine& te) {
    const auto& d = te.cur;
    te.act_rob = {};
    te.act_rob_head = 0;
    te.act_rob_count = 0;
    te.act_fetch_row = 0;
    te.act_fetch_line_in_row = (d.act >> 5);
    te.act_fetch_row_end_line = ((d.act + 4u * (u32(d.w) * d.k - 1u)) >> 5);
    te.act_fetch_done = false;
    te.act_has_cur_line = false;

    te.wt_rob = {};
    te.wt_rob_head = 0;
    te.wt_rob_count = 0;
    te.wt_fetch_idx = 0;
    te.wt_reuse_px_fetched = 0;
    if (!d.comp) {
        if (d.reuse) {
            // Line 0 for taps 0..min(7,k-1) on capture; if k>8, line 1 for taps 8..k-1 on every pixel
            te.wt_total_lines = (d.k > 8) ? 2 : 1;
        } else {
            u32 last_byte = d.wt + 4u * d.total_taps() - 1u;
            te.wt_total_lines = (last_byte >> 5) - (d.wt >> 5) + 1u;
        }
    } else {
        te.wt_total_lines = 0;
    }
    te.wt_fetch_done = false;

    te.idx_rob = {};
    te.idx_rob_head = 0;
    te.idx_rob_count = 0;
    te.idx_fetch_line = 0;
    if (d.gather) {
        u32 last_byte = d.idx + 2u * d.total_taps() - 1u;
        te.idx_total_lines = (last_byte >> 5) - (d.idx >> 5) + 1u;
    } else {
        te.idx_total_lines = 0;
    }
    te.idx_inspect_j = 0;
    te.coal = {};
    te.coal_seq_gen = 0;
    te.asm_fifo.clear();
    te.assembled_act.clear();
    te.rd_hold_valid = false;

    if (d.comp) {
        u32 vecs = d.reuse ? d.k : d.total_taps();
        te.comp.reset_stream(d.wt, vecs);
    }

    te.cur_r = 0;
    te.cur_c = 0;
    te.cur_t = 0;
    te.skip_run = 0;
    te.pixel_had_nz = false;
    te.scan_done = false;
    te.second_beat_pend = false;
    te.tap_comb_sum = 0;
    te.tap_comb_first_nz = false;
    te.direct_acc = 0;
}

void SimCore::tick() {
    // =========================================================================
    // Snapshot throttle enable for this cycle (before end-of-cycle activity update)
    // =========================================================================
    bool arith_en = true;
    if (throttle_tier == 1 && (throttle_phase & 3u) == 3u) arith_en = false;
    else if (throttle_tier == 2 && (throttle_phase & 1u) == 1u) arith_en = false;

    u32 cycle_active_lanes = 0;
    std::array<bool, 2> array_used_mac{false, false};

    // Pending responses generated this cycle to deliver at end of cycle (1-cycle reg)
    std::vector<MemResp> next_resps;
    // Local store read responses from previous cycle arrive at end of this cycle (2-cycle total latency)
    for (const auto& r : local_rd_pipe) next_resps.push_back(r);
    local_rd_pipe.clear();
    if (backing_resp_valid) {
        next_resps.push_back(backing_resp);
        backing_resp_valid = false;
    }
    backing_wr_drain = false;

    // Track cache bank usage this cycle for sleep/inactivity
    std::array<bool, 2> cache_bank_used{false, false};

    // =========================================================================
    // 1. LOCAL STORE ARBITRATION CANDIDATES (2 banks, 5 clients: e0_rd, e1_rd, e0_wr, e1_wr, dma_wr)
    // =========================================================================
    struct LocalReq {
        bool valid = false;
        bool is_write = false;
        u32 addr = 0;
        u32 wr_val = 0;
        u8 eng = 0;
        u8 kind = REQ_NONE;
        u8 slot = 0;
        u8 bank = 0;
    };
    // Clients: 0=e0_rd, 1=e1_rd, 2=e0_wr, 3=e1_wr, 4=dma_wr
    std::array<LocalReq, 5> local_reqs{};

    // =========================================================================
    // 2. TILE ENGINE READ PORT SELECTION (1 shared read port per engine)
    //    Priority: wt/comp > idx > act (verified wt > act!)
    // =========================================================================
    struct TileReadReq {
        bool valid = false;
        u32 line_addr = 0;
        u8 kind = REQ_NONE;
        u8 slot = 0;
        bool bypass = false;
        bool gather_origin = false;
    };
    std::array<TileReadReq, 2> tile_rd_reqs{};

    auto pick_tile_read = [&](u8 e) {
        auto& te = tiles[e];
        if (!te.desc_active || te.setup_stage != 2) return;
        // Ready/valid stability: if a previous read request was presented and not yet accepted, hold it!
        if (te.rd_hold_valid) {
            tile_rd_reqs[e] = {true, te.rd_hold_line, te.rd_hold_kind, te.rd_hold_slot, te.rd_hold_bypass, te.rd_hold_gather};
            return;
        }
        const auto& d = te.cur;

        std::array<TileReadReq, 3> cands{}; // 0=idx, 1=wt/comp, 2=act

        // 1) Weight / COMP refill request
        if (d.comp) {
            if (!te.lb_hit) {
                u32 pend = 0;
                int free_slot = -1;
                for (int s = 0; s < 2; ++s) {
                    if (te.comp.refill[s].valid) pend++;
                    else if (free_slot < 0) free_slot = s;
                }
                if (free_slot >= 0 && (te.comp.seg_count + pend) < 3u && te.comp.rem_vecs > 0) {
                    u32 boundary = (d.wt < 0x1000u) ? 0x1000u : (d.wt < 0x2000u) ? 0x2000u : (d.wt < 0x10000u) ? 0x10000u : MEM_SIZE;
                    if (te.comp.next_fetch_addr < boundary) {
                        cands[1] = {true, te.comp.next_fetch_addr, REQ_TILE_COMP, static_cast<u8>(free_slot), d.bypass, false};
                    }
                }
            }
        } else {
            bool need_wt = false;
            u32 wt_line = 0;
            if (!d.reuse) {
                if (!te.wt_fetch_done && te.wt_rob_count < 2u) {
                    wt_line = (d.wt & ~31u) + te.wt_fetch_idx * 32u;
                    need_wt = true;
                }
            } else {
                if (!te.lb_hit && te.wt_fetch_idx == 0 && te.wt_rob_count < 2u) {
                    wt_line = (d.wt & ~31u);
                    need_wt = true;
                } else if (d.k > 8 && te.wt_reuse_px_fetched < d.num_pixels() && te.wt_rob_count < 2u) {
                    if (te.lb_hit || te.wt_fetch_idx > 0) {
                        wt_line = (d.wt & ~31u) + 32u;
                        need_wt = true;
                    }
                }
            }
            if (need_wt) {
                u8 tail = static_cast<u8>((te.wt_rob_head + te.wt_rob_count) % 2u);
                cands[1] = {true, wt_line, REQ_TILE_WT, tail, d.bypass, false};
            }
        }

        // 0) Index ROB (GATHER, 2 entries)
        if (d.gather && te.idx_fetch_line < te.idx_total_lines && te.idx_rob_count < 2u) {
            u8 tail = static_cast<u8>((te.idx_rob_head + te.idx_rob_count) % 2u);
            u32 idx_line = (d.idx & ~31u) + te.idx_fetch_line * 32u;
            cands[0] = {true, idx_line, REQ_TILE_IDX, tail, d.bypass, false};
        }

        // 2) Activation (STRIDED 4-entry ROB or GATHER oldest unissued coalescing slot)
        if (d.gather) {
            int best_s = -1;
            for (u8 s = 0; s < 4; ++s) {
                if (te.coal[s].valid && !te.coal[s].issued) {
                    if (best_s < 0 || te.coal[s].alloc_seq < te.coal[best_s].alloc_seq) {
                        best_s = s;
                    }
                }
            }
            if (best_s >= 0) {
                cands[2] = {true, te.coal[best_s].line_addr, REQ_TILE_ACT, static_cast<u8>(best_s), d.bypass, true};
            }
        } else {
            if (!te.act_fetch_done && te.act_rob_count < 4u) {
                u8 tail = static_cast<u8>((te.act_rob_head + te.act_rob_count) % 4u);
                u32 act_line = te.act_fetch_line_in_row << 5;
                cands[2] = {true, act_line, REQ_TILE_ACT, tail, d.bypass, false};
            }
        }

        // Round-robin pick among active streams (0=idx, 1=wt/comp, 2=act)
        for (int off = 0; off < 3; ++off) {
            int idx = (te.rd_rr + off) % 3;
            if (cands[idx].valid) {
                tile_rd_reqs[e] = cands[idx];
                te.rd_hold_valid = true;
                te.rd_hold_line = cands[idx].line_addr;
                te.rd_hold_kind = cands[idx].kind;
                te.rd_hold_slot = cands[idx].slot;
                te.rd_hold_bypass = cands[idx].bypass;
                te.rd_hold_gather = cands[idx].gather_origin;
                break;
            }
        }
    };

    for (u8 e = 0; e < 2; ++e) pick_tile_read(e);

    // Helper: commit an accepted tile read request into its ROB/refill/coal state
    auto accept_tile_read = [&](u8 e) {
        auto& te = tiles[e];
        const auto& req = tile_rd_reqs[e];
        const auto& d = te.cur;
        te.rd_hold_valid = false;
        if (req.kind == REQ_TILE_IDX) te.rd_rr = 1;
        else if (req.kind == REQ_TILE_COMP || req.kind == REQ_TILE_WT) te.rd_rr = 2;
        else if (req.kind == REQ_TILE_ACT) te.rd_rr = 0;
        if (req.kind == REQ_TILE_COMP) {
            auto& rf = te.comp.refill[req.slot];
            rf.valid = true;
            rf.ready = false;
            rf.line_addr = req.line_addr;
            rf.seq = te.comp.next_fetch_seq++;
            te.comp.next_fetch_addr += 32u;
        } else if (req.kind == REQ_TILE_WT) {
            auto& ent = te.wt_rob[req.slot];
            ent.valid = true;
            ent.ready = false;
            ent.line_addr = req.line_addr;
            te.wt_rob_count++;
            if (!d.reuse) {
                te.wt_fetch_idx++;
                if (te.wt_fetch_idx >= te.wt_total_lines) te.wt_fetch_done = true;
            } else {
                if (!te.lb_hit && te.wt_fetch_idx == 0) {
                    te.wt_fetch_idx = 1;
                } else {
                    te.wt_reuse_px_fetched++;
                }
            }
        } else if (req.kind == REQ_TILE_IDX) {
            auto& ent = te.idx_rob[req.slot];
            ent.valid = true;
            ent.ready = false;
            ent.line_addr = req.line_addr;
            te.idx_rob_count++;
            te.idx_fetch_line++;
        } else if (req.kind == REQ_TILE_ACT) {
            if (d.gather) {
                te.coal[req.slot].issued = true;
            } else {
                auto& ent = te.act_rob[req.slot];
                ent.valid = true;
                ent.ready = false;
                ent.line_addr = req.line_addr;
                te.act_rob_count++;
                u32 prev_end_line = te.act_fetch_row_end_line;
                if (te.act_fetch_line_in_row < te.act_fetch_row_end_line) {
                    te.act_fetch_line_in_row++;
                } else {
                    te.act_fetch_row++;
                    while (te.act_fetch_row < d.h) {
                        u32 row_base = d.act + 4u * te.act_fetch_row * d.act_row_stride_w;
                        u32 first_l = row_base >> 5;
                        u32 end_l = (row_base + 4u * (u32(d.w) * d.k - 1u)) >> 5;
                        if (first_l == prev_end_line) {
                            first_l++;
                        }
                        if (first_l <= end_l) {
                            te.act_fetch_line_in_row = first_l;
                            te.act_fetch_row_end_line = end_l;
                            break;
                        }
                        prev_end_line = end_l;
                        te.act_fetch_row++;
                    }
                    if (te.act_fetch_row >= d.h) {
                        te.act_fetch_done = true;
                    }
                }
            }
        }
    };

    // Populate Local Store requests
    // Note: DIRECT write issues directly from mac_s2 when mac_s2 finishes a DIRECT pixel (at T+2)!
    std::array<bool, 2> dir_wr_req_from_s2{false, false};
    std::array<u32, 2> dir_wr_req_addr{0, 0};
    std::array<u32, 2> dir_wr_req_val{0, 0};
    std::array<u8, 2> dir_wr_req_k{0, 0};
    for (u8 e = 0; e < 2; ++e) {
        if (tile_rd_reqs[e].valid && is_local_addr(tile_rd_reqs[e].line_addr)) {
            local_reqs[e] = {true, false, tile_rd_reqs[e].line_addr, 0, e, tile_rd_reqs[e].kind, tile_rd_reqs[e].slot, static_cast<u8>(local_bank(tile_rd_reqs[e].line_addr))};
        }
        auto& te = tiles[e];
        if (te.mac_s2.valid && te.mac_s2.is_direct && (te.mac_s2.is_zero_pixel_end || te.mac_s2.is_last_tap)) {
            u32 wval = 0;
            if (!te.mac_s2.is_zero_pixel_end) {
                wval = te.mac_s2.is_first_nz ? static_cast<u32>(te.mac_s2.partial_sum)
                                             : (te.direct_acc + static_cast<u32>(te.mac_s2.partial_sum));
            }
            dir_wr_req_from_s2[e] = true;
            dir_wr_req_addr[e] = te.mac_s2.dest_addr;
            dir_wr_req_val[e] = wval;
            dir_wr_req_k[e] = te.mac_s2.k;
            local_reqs[2 + e] = {true, true, te.mac_s2.dest_addr, wval, e, REQ_NONE, 0, static_cast<u8>(local_bank(te.mac_s2.dest_addr))};
        }
    }
    // DMA local write candidate (client 4)
    if (dma.desc_active && is_local_addr(dma.cur.dst) && dma.stage_count > 0 && dma.stage[dma.stage_head].ready) {
        u32 dst_a = dma.stage[dma.stage_head].dst_addr;
        local_reqs[4] = {true, true, dst_a, 0, 2, REQ_NONE, 0, static_cast<u8>(local_bank(dst_a))};
    }

    // Arbitrate each of the 2 Local Store banks with Round-Robin!
    std::array<bool, 2> dir_wr_accepted{false, false};
    for (u8 b = 0; b < 2; ++b) {
        int winner = -1;
        for (int off = 0; off < 5; ++off) {
            int c = (local_banks[b].rr_ptr + off) % 5;
            if (local_reqs[c].valid && local_reqs[c].bank == b) {
                winner = c;
                break;
            }
        }
        if (winner >= 0) {
            local_banks[b].rr_ptr = static_cast<u8>((winner + 1) % 5);
            const auto& req = local_reqs[winner];
            if (!req.is_write) {
                accept_tile_read(req.eng);
                MemResp resp{};
                resp.valid = true;
                resp.line_addr = req.addr;
                resp.eng = req.eng;
                resp.kind = req.kind;
                resp.slot = req.slot;
                read_line(req.addr, resp.data);
                local_rd_pipe.push_back(resp);
            } else if (winner == 2 || winner == 3) {
                u8 e = static_cast<u8>(winner - 2);
                write_word(dir_wr_req_addr[e], dir_wr_req_val[e]);
                dir_wr_accepted[e] = true;
            } else if (winner == 4) {
                auto& line = dma.stage[dma.stage_head];
                std::memcpy(mem.data() + line.dst_addr, line.data.data(), 32);
                retire_dma_line(line.data);
                line.valid = false;
                line.ready = false;
                dma.stage_head = static_cast<u8>((dma.stage_head + 1u) % 8u);
                dma.stage_count--;
                dma.wr_col++;
                if (dma.wr_col >= dma.cur.lines_per_row) {
                    dma.wr_col = 0;
                    dma.wr_row++;
                }
            }
        }
    }

    // =========================================================================
    // 3. READ-ONLY CACHE (addresses >= 0x2000, bypass == 0)
    // =========================================================================
    // First deliver any pending cache hit/miss responses from previous cycles
    for (u8 b = 0; b < 2; ++b) {
        auto& cb = cache_banks[b];
        if (cb.miss_resp_valid) {
            next_resps.push_back(cb.miss_resp);
            cb.miss_resp_valid = false;
        }
        if (cb.hit_pend) {
            next_resps.push_back(cb.hit_resp);
            cb.hit_pend = false;
        }
        if (cb.hit_s1_valid) {
            cb.hit_resp = cb.hit_s1_resp;
            cb.hit_pend = true;
            cb.hit_s1_valid = false;
        }
    }

    // Snapshot whether each cache bank's miss controller was already busy at start of cycle (proper RTL reg)
    std::array<bool, 2> mc_was_busy{cache_banks[0].miss.busy, cache_banks[1].miss.busy};

    // Advance any already-running cache bank wake sequencers autonomously
    std::array<bool, 2> cb_woke_this_cycle{false, false};
    for (u8 b = 0; b < 2; ++b) {
        auto& cb = cache_banks[b];
        if (cb.sleeping && cb.wake_timer > 0) {
            cache_bank_used[b] = true;
            cb.wake_timer--;
            if (cb.wake_timer == 0) {
                cb.sleeping = false;
                cb.inact = 0;
            }
            cb_woke_this_cycle[b] = true;
        }
    }

    // Accept new cached tile reads into idle Cache Banks (0 or 1)
    for (u8 b = 0; b < 2; ++b) {
        auto& cb = cache_banks[b];
        if (mc_was_busy[b]) continue; // blocking miss controller per bank!

        int winner = -1;
        for (int off = 0; off < 2; ++off) {
            int e = (cb.rr_ptr + off) & 1;
            const auto& r = tile_rd_reqs[e];
            if (r.valid && !is_local_addr(r.line_addr) && !r.bypass && cache_bank(r.line_addr) == b) {
                winner = e;
                break;
            }
        }
        if (winner < 0) continue;

        cache_bank_used[b] = true;
        if (cb_woke_this_cycle[b]) continue; // still finishing wake cycle
        if (cb.sleeping) {
            cb.wake_timer = 3; // 4-cycle wake sequencer (this cycle + 3 more)
            continue;
        }

        cb.rr_ptr = static_cast<u8>((winner + 1) & 1);
        const auto& r = tile_rd_reqs[winner];
        accept_tile_read(static_cast<u8>(winner));

        u32 s = cache_set(r.line_addr);
        u16 tag = static_cast<u16>(cache_tag(r.line_addr));
        int hit_w = -1;
        for (int w = 0; w < 4; ++w) {
            if (cache_sets[s][w].valid && cache_sets[s][w].tag == tag) {
                hit_w = w;
                break;
            }
        }
        if (hit_w >= 0) {
            auto& way = cache_sets[s][hit_w];
            way.rrpv = 0;
            if (way.owner != static_cast<u8>(winner)) way.shared = true;
            cb.hit_s1_valid = true;
            cb.hit_s1_resp.valid = true;
            cb.hit_s1_resp.line_addr = r.line_addr;
            cb.hit_s1_resp.eng = static_cast<u8>(winner);
            cb.hit_s1_resp.kind = r.kind;
            cb.hit_s1_resp.slot = r.slot;
            cb.hit_s1_resp.data = way.data;
        } else {
            auto& mc = cb.miss;
            mc.busy = true;
            mc.stage = 1;
            mc.line_addr = r.line_addr;
            mc.eng = static_cast<u8>(winner);
            mc.kind = r.kind;
            mc.slot = r.slot;
            mc.gather_origin = r.gather_origin;
            mc.shared_fallback = false;
        }
    }

    // Advance active cache miss controllers (that were already busy at start of cycle)
    for (u8 b = 0; b < 2; ++b) {
        if (!mc_was_busy[b]) continue;
        auto& cb = cache_banks[b];
        auto& mc = cb.miss;
        cache_bank_used[b] = true;
        if (mc.stage == 1) {
            // Tag lookup cycle 2 (matches 3-cycle cache hit pipeline)
            mc.stage = 2;
        } else if (mc.stage == 2) {
            u32 s = cache_set(mc.line_addr);
            auto& ways = cache_sets[s];
            int vic = -1;
            for (int w = 0; w < 4; ++w) {
                if (!ways[w].valid) { vic = w; break; }
            }
            if (vic < 0) {
                for (int w = 0; w < 4; ++w) {
                    if (!ways[w].shared && ways[w].rrpv == 3) { vic = w; break; }
                }
            }
            if (vic < 0 && mc.shared_fallback) {
                for (int w = 0; w < 4; ++w) {
                    if (ways[w].rrpv == 3) { vic = w; break; }
                }
            }
            if (vic >= 0) {
                mc.victim_way = static_cast<u8>(vic);
                mc.stage = 3;
            } else {
                bool any_shared_3 = false;
                for (int w = 0; w < 4; ++w) {
                    if (ways[w].shared && ways[w].rrpv == 3) any_shared_3 = true;
                }
                if (any_shared_3) {
                    mc.shared_fallback = true;
                } else {
                    for (int w = 0; w < 4; ++w) {
                        if (ways[w].rrpv < 3) ways[w].rrpv++;
                    }
                }
            }
        } else if (mc.stage == 3) {
            if (cb.miss_skid.size() < 2u) {
                cb.miss_skid.push_back({mc.line_addr, b, mc.eng, mc.gather_origin});
                mc.stage = 4;
            }
        } else if (mc.stage == 5) {
            if (mc.timer > 0) mc.timer--;
            if (mc.timer == 0) {
                u32 s = cache_set(mc.line_addr);
                auto& way = cache_sets[s][mc.victim_way];
                way.valid = true;
                way.tag = static_cast<u16>(cache_tag(mc.line_addr));
                way.rrpv = mc.gather_origin ? 3 : 2;
                way.owner = mc.eng;
                way.shared = false;
                way.data = mc.fill_data;
                cb.miss_resp_valid = true;
                cb.miss_resp.valid = true;
                cb.miss_resp.line_addr = mc.line_addr;
                cb.miss_resp.eng = mc.eng;
                cb.miss_resp.kind = mc.kind;
                cb.miss_resp.slot = mc.slot;
                cb.miss_resp.data = mc.fill_data;
                mc.busy = false;
                mc.stage = 0;
            }
        }
    }

    // Update cache bank inactivity / sleep (threshold = 21)
    for (u8 b = 0; b < 2; ++b) {
        auto& cb = cache_banks[b];
        if (cache_bank_used[b]) {
            if (!cb.sleeping) cb.inact = 0;
        } else if (!cb.sleeping) {
            cb.inact++;
            if (cb.inact >= 21u) cb.sleeping = true;
        }
    }

    // Snapshot wr_skid size at start of cycle so Vector Unit does not see Backing/Ext same-cycle pop
    const u32 wr_skid_size_start = static_cast<u32>(wr_skid.size());

    // =========================================================================
    // 4. BACKING SRAM (0x002000..0x00ffff, single-port, 6-cycle latency & throughput)
    // =========================================================================
    if (!backing.busy) {
        // Arbitrate between: write skid (backing write), cache miss skid (0, 1), tile bypass reads (0, 1)
        bool launched = false;
        auto try_wr = [&]() {
            if (!wr_skid.empty() && is_backing_addr(wr_skid.front().line_addr)) {
                backing.busy = true;
                backing.timer = 6;
                backing.is_write = true;
                backing.wr_entry = wr_skid.front();
                wr_skid.pop_front();
                launched = true;
            }
        };
        if (urgency) try_wr();
        if (!launched) {
            for (int off = 0; off < 2; ++off) {
                u8 b = static_cast<u8>((backing.rr_ptr + off) & 1);
                if (!cache_banks[b].miss_skid.empty() && is_backing_addr(cache_banks[b].miss_skid.front().line_addr)) {
                    auto mr = cache_banks[b].miss_skid.front();
                    cache_banks[b].miss_skid.pop_front();
                    backing.busy = true;
                    backing.timer = 6;
                    backing.is_write = false;
                    backing.to_cache = true;
                    backing.cache_bank = b;
                    backing.line_addr = mr.line_addr;
                    backing.rr_ptr = static_cast<u8>((b + 1) & 1);
                    launched = true;
                    break;
                }
            }
        }
        if (!launched) {
            for (u8 e = 0; e < 2; ++e) {
                const auto& r = tile_rd_reqs[e];
                if (r.valid && r.bypass && is_backing_addr(r.line_addr)) {
                    accept_tile_read(e);
                    backing.busy = true;
                    backing.timer = 6;
                    backing.is_write = false;
                    backing.to_cache = false;
                    backing.line_addr = r.line_addr;
                    backing.eng = e;
                    backing.kind = r.kind;
                    backing.slot = r.slot;
                    launched = true;
                    break;
                }
            }
        }
        if (!launched && !urgency) try_wr();
    }
    if (backing.busy) {
        backing.timer--;
        if (backing.timer == 0) {
            backing.busy = false;
            if (backing.is_write) {
                write_line_masked(backing.wr_entry.line_addr, backing.wr_entry.word_mask, backing.wr_entry.words);
                // 1-cycle write completion / drain register (matches 7-cycle read/write drain)
                backing_wr_drain = true;
            } else if (backing.to_cache) {
                auto& mc = cache_banks[backing.cache_bank].miss;
                read_line(backing.line_addr, mc.fill_data);
                mc.stage = 5;
                mc.timer = 1; // +1 cycle fill/return after 6c backing -> 10c total per bank miss
            } else {
                backing_resp_valid = true;
                backing_resp.valid = true;
                backing_resp.line_addr = backing.line_addr;
                backing_resp.eng = backing.eng;
                backing_resp.kind = backing.kind;
                backing_resp.slot = backing.slot;
                read_line(backing.line_addr, backing_resp.data);
            }
        }
    }

    // =========================================================================
    // 5. EXTERNAL MEMORY (0x010000..0xffffff) & DMA STAGING
    // =========================================================================
    // 5a. Advance DMA descriptor & issue DMA read requests into external memory
    if (!dma.desc_active && !dma.fifo.empty()) {
        dma.cur = dma.fifo.front();
        dma.fifo.pop_front();
        dma.desc_active = true;
        dma.rd_row = 0;
        dma.rd_col = 0;
        dma.wr_row = 0;
        dma.wr_col = 0;
    }

    // Helper: free slot in 8-entry ext_q
    auto find_free_ext_q = [&]() -> int {
        for (int i = 0; i < 8; ++i) {
            if (!ext_q[i].valid) return i;
        }
        return -1;
    };

    // Read admission port (1/cycle): cache miss skid, tile bypass read, DMA read
    {
        int qslot = find_free_ext_q();
        if (qslot >= 0) {
            bool admitted = false;
            // Cache miss skids
            for (int off = 0; off < 2 && !admitted; ++off) {
                u8 b = static_cast<u8>((ext_rd_rr + off) & 1);
                if (!cache_banks[b].miss_skid.empty() && is_ext_addr(cache_banks[b].miss_skid.front().line_addr)) {
                    auto mr = cache_banks[b].miss_skid.front();
                    cache_banks[b].miss_skid.pop_front();
                    ext_q[qslot] = {true, false, mr.line_addr, mr.eng, REQ_CACHE_MISS, 0, b, true, 0, 0, {}};
                    ext_rd_rr = static_cast<u8>((b + 1) & 1);
                    admitted = true;
                }
            }
            // Bypass tile reads
            for (u8 e = 0; e < 2 && !admitted; ++e) {
                const auto& r = tile_rd_reqs[e];
                if (r.valid && r.bypass && is_ext_addr(r.line_addr)) {
                    accept_tile_read(e);
                    ext_q[qslot] = {true, false, r.line_addr, e, r.kind, r.slot, 0, false, 0, 0, {}};
                    admitted = true;
                }
            }
            // DMA read
            if (!admitted && dma.desc_active && dma.rd_row < dma.cur.rows && dma.stage_count < 8u) {
                u32 src_a = dma.cur.src + 32u * (u32(dma.rd_row) * dma.cur.src_row_stride_lines + dma.rd_col);
                u32 dst_a = dma.cur.dst + 32u * (u32(dma.rd_row) * dma.cur.dst_row_stride_lines + dma.rd_col);
                u8 st_idx = static_cast<u8>((dma.stage_head + dma.stage_count) % 8u);
                dma.stage[st_idx] = {true, false, dst_a, {}};
                dma.stage_count++;
                ext_q[qslot] = {true, false, src_a, 2, REQ_DMA_RD, st_idx, 0, false, 0, 0, {}};
                dma.rd_col++;
                if (dma.rd_col >= dma.cur.lines_per_row) {
                    dma.rd_col = 0;
                    dma.rd_row++;
                }
            }
        }
    }

    // Write admission port (1/cycle): ACC wr_skid (ext), DMA ext write
    {
        int qslot = find_free_ext_q();
        if (qslot >= 0) {
            if (!wr_skid.empty() && is_ext_addr(wr_skid.front().line_addr)) {
                auto we = wr_skid.front();
                wr_skid.pop_front();
                ext_q[qslot] = {true, true, we.line_addr, we.eng, REQ_NONE, 0, 0, false, 0, 0, we};
            } else if (dma.desc_active && is_ext_addr(dma.cur.dst) && dma.stage_count > 0 && dma.stage[dma.stage_head].ready) {
                auto& line = dma.stage[dma.stage_head];
                WriteSkidEntry we{};
                we.line_addr = line.dst_addr;
                we.word_mask = 0xffu;
                we.eng = 2;
                for (u32 w = 0; w < 8; ++w) we.words[w] = load_u32(line.data.data() + 4 * w);
                ext_q[qslot] = {true, true, line.dst_addr, 2, REQ_NONE, 0, 0, false, 0, 0, we};
                // Retire DMA line on external write commit
                retire_dma_line(line.data);
                line.valid = false;
                line.ready = false;
                dma.stage_head = static_cast<u8>((dma.stage_head + 1u) % 8u);
                dma.stage_count--;
                dma.wr_col++;
                if (dma.wr_col >= dma.cur.lines_per_row) {
                    dma.wr_col = 0;
                    dma.wr_row++;
                }
            }
        }
    }

    // Check DMA descriptor completion
    if (dma.desc_active && dma.wr_row >= dma.cur.rows && dma.stage_count == 0) {
        dma.desc_active = false;
    }

    // 5b. External memory bank timers, data bus, and FR-FCFS scheduling (initial model)
    if (ext_bus_timer > 0) ext_bus_timer--;
    if (ext_turnaround_timer > 0) ext_turnaround_timer--;
    std::array<bool, 4> ext_bank_used{false, false, false, false};
    for (u8 b = 0; b < 4; ++b) {
        if (ext_banks[b].busy_timer > 0) {
            ext_banks[b].busy_timer--;
            ext_bank_used[b] = true;
        }
    }
    for (auto& tx : ext_q) {
        if (tx.valid) tx.age++;
    }

    // Pick next transaction from ext_q if data bus and turnaround are ready
    if (ext_bus_timer == 0 && ext_turnaround_timer == 0) {
        int best = -1;
        int best_score = -1;
        for (int i = 0; i < 8; ++i) {
            const auto& tx = ext_q[i];
            if (!tx.valid) continue;
            u8 b = static_cast<u8>(ext_bank(tx.line_addr));
            if (ext_banks[b].busy_timer > 0) continue;
            if (ext_banks[b].sleeping) {
                ext_bank_used[b] = true;
                if (ext_banks[b].wake_timer == 0) ext_banks[b].wake_timer = 8;
                ext_banks[b].wake_timer--;
                if (ext_banks[b].wake_timer == 0) {
                    ext_banks[b].sleeping = false;
                    ext_banks[b].inact = 0;
                }
                continue;
            }
            u16 pg = static_cast<u16>(ext_page(tx.line_addr));
            bool page_hit = ext_banks[b].open_valid && ext_banks[b].open_page == pg;
            int score = (page_hit ? 1000 : 0) + static_cast<int>(tx.age);
            if (score > best_score) {
                best_score = score;
                best = i;
            }
        }
        if (best >= 0) {
            auto tx = ext_q[best];
            ext_q[best].valid = false;
            u8 b = static_cast<u8>(ext_bank(tx.line_addr));
            u16 pg = static_cast<u16>(ext_page(tx.line_addr));
            bool page_hit = ext_banks[b].open_valid && ext_banks[b].open_page == pg;
            bool was_open = ext_banks[b].open_valid;
            u8 svc = page_hit ? 6 : (was_open ? 12 : 10);
            ext_banks[b].open_valid = true;
            ext_banks[b].open_page = pg;
            ext_banks[b].busy_timer = svc;
            ext_bank_used[b] = true;
            ext_bus_timer = 4;
            if (tx.is_write) {
                write_line_masked(tx.wr_entry.line_addr, tx.wr_entry.word_mask, tx.wr_entry.words);
            } else if (tx.to_cache) {
                auto& mc = cache_banks[tx.cache_bank].miss;
                read_line(tx.line_addr, mc.fill_data);
                mc.stage = 5;
                mc.timer = svc;
            } else {
                MemResp resp{};
                resp.valid = true;
                resp.line_addr = tx.line_addr;
                resp.eng = tx.eng;
                resp.kind = tx.kind;
                resp.slot = tx.slot;
                read_line(tx.line_addr, resp.data);
                next_resps.push_back(resp);
            }
        }
    }
    for (u8 b = 0; b < 4; ++b) {
        if (ext_bank_used[b]) {
            if (!ext_banks[b].sleeping) ext_banks[b].inact = 0;
        } else if (!ext_banks[b].sleeping) {
            ext_banks[b].inact++;
            if (ext_banks[b].inact >= 24u) {
                ext_banks[b].sleeping = true;
                ext_banks[b].open_valid = false;
            }
        }
    }

    // =========================================================================
    // 6. SHARED ACC SRAM (4 single-port banks x 8 rows, 2-stage RMW) + PARITY SCRUBBER + 24-entry FIFO
    // =========================================================================
    // Snapshot per-tile acc_skid sizes at start of cycle (proper registered FIFO occupancy!)
    std::array<u32, 2> acc_skid_size_start{
        static_cast<u32>(tiles[0].acc_skid.size()),
        static_cast<u32>(tiles[1].acc_skid.size())
    };

    std::array<bool, 4> acc_bank_port_busy{false, false, false, false};
    std::array<bool, 4> acc_bank_s1_used{false, false, false, false};
    std::array<bool, 2> eng_stage2_busy{false, false};
    bool acc_comp_port_used = false;

    // 6a. Advance already-running parity scrub cycle (occupies scrub_busy_bank port!)
    bool scrub_active_this_cycle = false;
    if (scrub_busy_timer > 0) {
        scrub_active_this_cycle = true;
        acc_bank_port_busy[scrub_busy_bank] = true;
        scrub_busy_timer--;
        if (scrub_busy_timer == 0) {
            if (scrub_busy_dirty) {
                acc_banks[scrub_busy_bank].dirty_mask &= static_cast<u8>(~(1u << scrub_busy_row));
            }
            scrub_cursor = static_cast<u8>((scrub_cursor + 1u) & 31u);
            scrub_preempt = false;
            scrub_pending = false;
            scrub_defer_cnt = 0;
        }
    }

    // 6b. Complete stage 2 of each engine:
    // - Non-last tap (!is_last): writes back to SRAM -> needs !acc_bank_port_busy[bank]; occupies bank port and blocks engine's S1!
    // - Last tap (is_last): completes add + pushes acc_fifo via shared 1-per-cycle completion port ->
    //   does NOT occupy bank port, and if pushed allows next pixel's first_nz S1 to overlap!
    bool both_s2_last = (acc_s2[0].valid && acc_s2[0].is_last) && (acc_s2[1].valid && acc_s2[1].is_last);
    u8 comp_start = acc_comp_rr;
    for (int off = 0; off < 2; ++off) {
        u8 e = static_cast<u8>((comp_start + off) & 1);
        auto& s2 = acc_s2[e];
        if (!s2.valid) continue;
        if (s2.is_last) {
            if (!acc_comp_port_used && acc_fifo.size() < 24u) {
                acc_fifo.push_back({s2.eng, s2.p, s2.dest, false, s2.k, s2.ch_grp, s2.post, s2.val});
                s2.valid = false;
                acc_comp_port_used = true;
                if (both_s2_last) acc_comp_rr = static_cast<u8>((e + 1) & 1);
            } else {
                eng_stage2_busy[e] = true;
            }
        } else {
            eng_stage2_busy[e] = true;
            if (!acc_bank_port_busy[s2.bank]) {
                acc_bank_port_busy[s2.bank] = true;
                acc_banks[s2.bank].words[s2.row] = s2.val;
                acc_banks[s2.bank].dirty_mask |= static_cast<u8>(1u << s2.row);
                s2.valid = false;
            }
        }
    }

    // 6c. Check if pending parity scrub can start on target bank (defers up to 8 cycles when bank wanted, then preempts!)
    if (!scrub_active_this_cycle && scrub_pending) {
        u8 tb = static_cast<u8>(scrub_cursor & 3u);
        u8 trow = static_cast<u8>(scrub_cursor >> 2);
        bool s1_wants_tb = false;
        for (u8 e = 0; e < 2; ++e) {
            if (!eng_stage2_busy[e] && !tiles[e].acc_skid.empty()) {
                const auto& sk = tiles[e].acc_skid.front();
                if (!sk.is_all_zero && !sk.is_first_nz && (sk.p & 3u) == tb) {
                    s1_wants_tb = true;
                }
            }
        }
        bool bank_wanted = acc_bank_port_busy[tb] || s1_wants_tb;
        if (!bank_wanted || (scrub_preempt && !acc_bank_port_busy[tb])) {
            bool is_d = (acc_banks[tb].dirty_mask & (1u << trow)) != 0;
            u8 dur = is_d ? 4u : 2u;
            acc_bank_port_busy[tb] = true;
            scrub_busy_bank = tb;
            scrub_busy_row = trow;
            scrub_busy_dirty = is_d;
            scrub_busy_timer = static_cast<u8>(dur - 1u);
            scrub_active_this_cycle = true;
        } else {
            scrub_defer_cnt++;
            if (scrub_defer_cnt >= 8u) scrub_preempt = true;
        }
    }

    // 6d. Admit from per-tile 2-entry acc_skid buffers into ACC banks Stage 1!
    // Each bank accepts at most 1 Stage-1 admission per cycle (acc_bank_s1_used[b]), arbitrated by bank rr_ptr.
    // - first_nz: Stage 1 does NOT read SRAM (so can overlap another engine's Stage 2 writeback on bank b!);
    //   Stage 2 writes SRAM (or pushes acc_fifo for k=1).
    // - !first_nz (middle / last_tap): Stage 1 reads SRAM (needs !acc_bank_port_busy[b]).
    std::array<bool, 2> eng_admitted{false, false};
    bool same_bank_req = false;
    u8 contended_bank = 0;
    if (!tiles[0].acc_skid.empty() && !tiles[1].acc_skid.empty() &&
        !tiles[0].acc_skid.front().is_all_zero && !tiles[1].acc_skid.front().is_all_zero &&
        !eng_stage2_busy[0] && !eng_stage2_busy[1]) {
        u8 b0 = static_cast<u8>(tiles[0].acc_skid.front().p & 3u);
        u8 b1 = static_cast<u8>(tiles[1].acc_skid.front().p & 3u);
        if (b0 == b1) {
            same_bank_req = true;
            contended_bank = b0;
        }
    }
    u8 first_eng = same_bank_req ? acc_banks[contended_bank].rr_ptr : acc_admit_phase;
    for (int off = 0; off < 2; ++off) {
        u8 e = static_cast<u8>((first_eng + off) & 1);
        auto& te = tiles[e];
        if (te.acc_skid.empty()) continue;
        const auto& sk = te.acc_skid.front();
        if (sk.is_all_zero) {
            if (!acc_comp_port_used && acc_fifo.size() < 24u) {
                acc_fifo.push_back({e, sk.p, sk.dest_addr, true, sk.k, sk.ch_grp, sk.post, 0u});
                te.acc_skid.pop_front();
                eng_admitted[e] = true;
                acc_comp_port_used = true;
            }
            continue;
        }
        if (eng_stage2_busy[e]) continue;
        u8 b = static_cast<u8>(sk.p & 3u);
        u8 row = static_cast<u8>((e << 2) | ((sk.p >> 2) & 3u));
        u32 slot_bit = 16u * e + (sk.p & 15u);
        if (acc_bank_s1_used[b]) continue;
        if (!sk.is_first_nz && acc_bank_port_busy[b]) continue;
        if (sk.is_first_nz && (pending_drain_mask & (1u << slot_bit))) continue;
        if (sk.is_last_tap && acc_fifo.size() >= 24u) continue;

        auto& ab = acc_banks[b];
        acc_bank_s1_used[b] = true;
        if (!sk.is_first_nz) acc_bank_port_busy[b] = true; // Stage 1 Read uses bank port

        u32 nv = sk.is_first_nz ? static_cast<u32>(sk.sum) : (ab.words[row] + static_cast<u32>(sk.sum));
        if (sk.is_last_tap) {
            // Last tap consumes live accumulator slot -> slot is no longer dirty for parity scrubber!
            ab.dirty_mask &= static_cast<u8>(~(1u << row));
            pending_drain_mask |= (1u << slot_bit);
        }
        auto& s2 = acc_s2[e];
        s2.valid = true;
        s2.bank = b;
        s2.row = row;
        s2.val = nv;
        s2.is_last = sk.is_last_tap;
        s2.eng = e;
        s2.p = sk.p;
        s2.dest = sk.dest_addr;
        s2.k = sk.k;
        s2.ch_grp = sk.ch_grp;
        s2.post = sk.post;

        te.acc_skid.pop_front();
        eng_admitted[e] = true;
    }
    if (same_bank_req && (eng_admitted[0] != eng_admitted[1])) {
        acc_banks[contended_bank].rr_ptr = eng_admitted[0] ? 1 : 0;
    }
    if (eng_admitted[0] != eng_admitted[1]) {
        acc_admit_phase = eng_admitted[0] ? 1 : 0;
    } else if (eng_admitted[0] && eng_admitted[1]) {
        acc_admit_phase ^= 1u;
    }

    // 6e. Advance free-running 128-cycle parity scrubber interval timer
    scrub_interval_cnt++;
    if (scrub_interval_cnt >= 128u) {
        scrub_interval_cnt = 0;
        if (!scrub_pending && scrub_busy_timer == 0) {
            scrub_pending = true;
            scrub_defer_cnt = 0;
            scrub_preempt = false;
        }
    }

    // =========================================================================
    // 7. VECTOR OUTPUT UNIT & CHAINING BUFFER (ACC PATH)
    // =========================================================================
    // 7a. Advance active vector unit (gated by arith_en throttle!) -> commit to wr_skid
    // Note: vec operates in-place on chain[vec_eng], releasing chain[vec_eng] on commit!
    if (vec_busy) {
        if (arith_en) {
            cycle_active_lanes += 1u;
            if (vec_timer > 0) vec_timer--;
        }
        if (vec_timer == 0 && wr_skid_size_start < 2u) {
            auto& cb = chain[vec_eng];
            WriteSkidEntry we{};
            we.line_addr = cb.line_addr;
            we.eng = vec_eng;
            for (u8 i = 0; i < cb.count; ++i) {
                const auto& it = cb.items[i];
                u32 out_val = postprocess(it.acc_val, cb.ch_grp, cb.post);
                we.word_mask |= static_cast<u8>(1u << it.word_pos);
                we.words[it.word_pos] = out_val;
                if (!it.is_zero) {
                    u32 slot_bit = 16u * vec_eng + (it.p & 15u);
                    pending_drain_mask &= ~(1u << slot_bit);
                }
                retire_tile_pixel(vec_eng, out_val, it.k);
                tiles[vec_eng].acc_commit_cnt++;
            }
            wr_skid.push_back(we);
            cb.active = false;
            cb.count = 0;
            cb.age = 0;
            vec_busy = false;
        }
    }

    // 7b. Trigger vector issue from ALREADY-populated chaining buffers (vec stalls at commit if wr_skid is full!)
    u8 max_chain = urgency ? 2u : 4u;
    if (!vec_busy) {
        int pick = -1;
        for (int off = 0; off < 2; ++off) {
            u8 e = static_cast<u8>((vec_rr + off) & 1);
            auto& cb = chain[e];
            if (!cb.active) continue;
            bool ctx_change = !acc_fifo.empty() && acc_fifo.front().eng == e &&
                              ((acc_fifo.front().dest_addr & ~31u) != cb.line_addr ||
                               acc_fifo.front().ch_grp != cb.ch_grp ||
                               acc_fifo.front().post != cb.post);
            bool eng_in_banks = acc_s2[e].valid;
            bool eng_in_fifo = false;
            for (const auto& fe : acc_fifo) {
                if (fe.eng == e) { eng_in_fifo = true; break; }
            }
            bool upstream_empty = tiles[e].acc_skid.empty() && !tiles[e].mac_s1.valid && !tiles[e].mac_s2.valid && !eng_in_banks && !eng_in_fifo;
            bool draining = !tiles[e].desc_active && !tiles[e].desc_offered && tiles[e].fifo.empty() && upstream_empty;
            bool wait_dir = tiles[e].wait_acc_drain && upstream_empty;
            bool should_flush = (cb.count >= max_chain) || ctx_change || (cb.age >= 32u) || draining || wait_dir;
            if (should_flush) {
                pick = e;
                break;
            }
        }
        if (pick >= 0) {
            vec_rr = static_cast<u8>((pick + 1) & 1);
            vec_busy = true;
            vec_eng = static_cast<u8>(pick);
            // PASS=1, RELU=2, QUANT=3 cycles
            vec_timer = static_cast<u8>(chain[pick].post == POST_PASS ? 1 : (chain[pick].post == POST_RELU ? 2 : 3));
        }
    }

    // Age already-active chaining buffers (not currently locked by vec)
    for (u8 e = 0; e < 2; ++e) {
        if (chain[e].active && !(vec_busy && vec_eng == e)) chain[e].age++;
    }

    // 7c. Feed chaining buffers from 24-entry acc_fifo (blocked for engine e while vec holds chain[e])
    if (!acc_fifo.empty()) {
        const auto& head = acc_fifo.front();
        if (!(vec_busy && vec_eng == head.eng)) {
            auto& cb = chain[head.eng];
            u32 line = head.dest_addr & ~31u;
            u8 wpos = static_cast<u8>((head.dest_addr >> 2) & 7u);
            bool can_merge = !cb.active || (cb.count < max_chain && cb.line_addr == line && cb.ch_grp == head.ch_grp && cb.post == head.post);
            if (can_merge) {
                if (!cb.active) {
                    cb.active = true;
                    cb.line_addr = line;
                    cb.ch_grp = head.ch_grp;
                    cb.post = head.post;
                    cb.count = 0;
                    cb.age = 0;
                }
                cb.items[cb.count++] = {wpos, head.k, head.acc_val, head.p, head.is_zero};
                acc_fifo.pop_front();
            }
        }
    }

    // Update urgency hysteresis on 24-entry acc_fifo
    if (!urgency && acc_fifo.size() >= 16u) urgency = true;
    else if (urgency && acc_fifo.size() <= 6u) urgency = false;

    // =========================================================================
    // 8. PER-TILE PIPELINE: DIRECT WRITE -> MAC S2 -> MAC S1 -> SCANNER -> GATHER/COMP
    // =========================================================================
    for (u8 e = 0; e < 2; ++e) {
        auto& te = tiles[e];
        const bool had_pipe_busy_start = te.mac_s1.valid || te.mac_s2.valid || te.dir_wr_valid || te.second_beat_pend;
        // Snapshot start-of-cycle FIFO occupancies for proper registered RTL (no same-cycle pop->push bypass)
        const u32 asm_fifo_size_start = static_cast<u32>(te.asm_fifo.size());
        const u32 dec_q_size_start = static_cast<u32>(te.comp.dec_q.size());
        std::array<u8, 4> coal_ref_start{};
        for (int s = 0; s < 4; ++s) coal_ref_start[s] = te.coal[s].valid ? te.coal[s].ref_cnt : 0;

        // 8a/8b. MAC stage 2 -> DIRECT write (at T+2!) or ACC skid
        bool mac_backpressure = false;
        if (te.mac_s2.valid) {
            const auto& b2 = te.mac_s2;
            if (b2.is_direct) {
                if (dir_wr_req_from_s2[e]) {
                    if (dir_wr_accepted[e]) {
                        te.direct_acc = dir_wr_req_val[e];
                        retire_tile_pixel(e, dir_wr_req_val[e], dir_wr_req_k[e]);
                        te.mac_s2.valid = false;
                    } else {
                        mac_backpressure = true;
                    }
                } else {
                    if (b2.is_first_nz) te.direct_acc = static_cast<u32>(b2.partial_sum);
                    else te.direct_acc += static_cast<u32>(b2.partial_sum);
                    te.mac_s2.valid = false;
                }
            } else {
                // ACC path: combine 2 partial beats of a 3/4-lane tap before pushing to 2-entry acc_skid
                if (b2.is_zero_pixel_end) {
                    if (acc_skid_size_start[e] < 2u) {
                        te.acc_skid.push_back({true, false, true, b2.p, b2.dest_addr, b2.k, b2.ch_grp, b2.post, 0});
                        te.acc_upstream_cnt++;
                        te.mac_s2.valid = false;
                    } else {
                        mac_backpressure = true;
                    }
                } else if (b2.is_second_partial) {
                    // First of 2 beats: hold in tap_comb_sum
                    te.tap_comb_sum = b2.partial_sum;
                    te.tap_comb_first_nz = b2.is_first_nz;
                    te.mac_s2.valid = false;
                } else {
                    if (acc_skid_size_start[e] < 2u) {
                        i32 total = b2.partial_sum + te.tap_comb_sum;
                        bool first_nz = b2.is_first_nz || te.tap_comb_first_nz;
                        te.tap_comb_sum = 0;
                        te.tap_comb_first_nz = false;
                        te.acc_skid.push_back({false, first_nz, b2.is_last_tap, b2.p, b2.dest_addr, b2.k, b2.ch_grp, b2.post, total});
                        if (b2.is_last_tap) te.acc_upstream_cnt++;
                        te.mac_s2.valid = false;
                    } else {
                        mac_backpressure = true;
                    }
                }
            }
        }

        // 8c. MAC stage 1 -> MAC stage 2
        if (!mac_backpressure && te.mac_s1.valid && !te.mac_s2.valid) {
            te.mac_s2 = te.mac_s1;
            te.mac_s1.valid = false;
        }

        // 8d. Scanner -> MAC stage 1
        // Helper to peek/pop activation & weight words for tap (r, c, t)
        if (te.lb_commit_stall) {
            // 1-cycle loop buffer commit bubble after pixel 0 capture completes
            te.lb_commit_stall = false;
        } else if (te.desc_active && te.setup_stage == 2 && !te.scan_done) {
            const auto& d = te.cur;

            auto get_act_word = [&](u32 r, u32 c, u32 t, u32& out_w, u32 lookahead) -> bool {
                if (d.gather) {
                    if (te.asm_fifo.size() <= lookahead) return false;
                    const auto& ae = te.asm_fifo[lookahead];
                    if (ae.is_zero) {
                        out_w = 0u;
                        return true;
                    }
                    const auto& cs = te.coal[ae.slot];
                    if (!cs.valid || !cs.ready) return false;
                    out_w = load_u32(cs.data.data() + 4u * ae.word_sel);
                    return true;
                }
                u32 word_addr = d.act + 4u * (r * d.act_row_stride_w + c * d.k + t);
                u32 line_addr = word_addr & ~31u;
                for (u8 i = 0; i < te.act_rob_count; ++i) {
                    u8 idx = static_cast<u8>((te.act_rob_head + i) % 4u);
                    if (te.act_rob[idx].valid && te.act_rob[idx].line_addr == line_addr) {
                        if (!te.act_rob[idx].ready) return false;
                        out_w = load_u32(te.act_rob[idx].data.data() + (word_addr & 31u));
                        return true;
                    }
                }
                return false;
            };

            auto get_wt_word = [&](u32 p, u32 t, u32& out_w, u32 lookahead) -> bool {
                if (d.reuse && t < 8u) {
                    if (te.lb_hit) {
                        out_w = te.loop_buf[te.lb_hit_slot].words[t];
                        return true;
                    }
                    if (p > 0) {
                        out_w = te.lb_cap_words[t];
                        return true;
                    }
                    // p == 0 capture: read from COMP dec_q or DENSE wt_rob
                }
                if (d.comp) {
                    if (te.comp.dec_q.size() <= lookahead) return false;
                    out_w = te.comp.dec_q[lookahead];
                    return true;
                }
                u32 j = d.reuse ? t : (p * d.k + t);
                u32 word_addr = d.wt + 4u * j;
                u32 line_addr = word_addr & ~31u;
                for (u8 i = 0; i < te.wt_rob_count; ++i) {
                    u8 idx = static_cast<u8>((te.wt_rob_head + i) % 2u);
                    if (te.wt_rob[idx].valid && te.wt_rob[idx].line_addr == line_addr) {
                        if (!te.wt_rob[idx].ready) return false;
                        out_w = load_u32(te.wt_rob[idx].data.data() + (word_addr & 31u));
                        return true;
                    }
                }
                return false;
            };

            auto advance_tap = [&](u32 count) {
                for (u32 step = 0; step < count; ++step) {
                    u32 p = te.cur_r * d.w + te.cur_c;
                    u32 t = te.cur_t;
                    // Capture loop buffer word on pixel 0 if capturing
                    if (d.reuse && !te.lb_hit && p == 0 && t < 8u) {
                        u32 ww = 0;
                        get_wt_word(p, t, ww, 0);
                        te.lb_cap_words[t] = ww;
                        te.lb_cap_count++;
                        if (te.lb_cap_count == std::min<u8>(d.k, 8u)) {
                            if (!te.lb_cap_saw_reload) {
                                // Install into loop buffer LRU slot
                                int vic = -1;
                                for (int s = 0; s < 4; ++s) {
                                    if (!te.loop_buf[s].valid) { vic = s; break; }
                                }
                                if (vic < 0) {
                                    vic = 0;
                                    for (int s = 1; s < 4; ++s) {
                                        if (te.loop_buf[s].lru_stamp < te.loop_buf[vic].lru_stamp) vic = s;
                                    }
                                }
                                auto& slot = te.loop_buf[vic];
                                slot.valid = true;
                                slot.wt = d.wt;
                                slot.k = d.k;
                                slot.comp = d.comp;
                                slot.epoch = d.comp ? te.epoch : 0;
                                slot.lru_stamp = ++te.lb_lru_clock;
                                slot.words = te.lb_cap_words;
                            }
                            te.lb_commit_stall = true;
                        }
                    }

                    // Consume assembled act entry directly from asm_fifo in GATHER
                    // Defer freeing ref_cnt==0 slots until AFTER idx_inspect so same-cycle merges see live slots!
                    if (d.gather) {
                        auto ae = te.asm_fifo.front();
                        te.asm_fifo.pop_front();
                        if (!ae.is_zero) {
                            auto& cs = te.coal[ae.slot];
                            if (cs.ref_cnt > 0) cs.ref_cnt--;
                        }
                    }
                    // Consume COMP dec_q word if using COMP stream
                    if (d.comp && !(d.reuse && (te.lb_hit || p > 0))) {
                        te.comp.dec_q.pop_front();
                    }

                    // Advance (r, c, t)
                    u32 old_act_line = (d.act + 4u * (te.cur_r * d.act_row_stride_w + te.cur_c * d.k + te.cur_t)) & ~31u;
                    u32 old_wt_line = (d.wt + 4u * (d.reuse ? te.cur_t : (p * d.k + te.cur_t))) & ~31u;
                    bool was_last_of_tile = (te.cur_r + 1 == d.h && te.cur_c + 1 == d.w && te.cur_t + 1 == d.k);

                    te.cur_t++;
                    if (te.cur_t >= d.k) {
                        te.cur_t = 0;
                        te.pixel_had_nz = false;
                        te.cur_c++;
                        if (te.cur_c >= d.w) {
                            te.cur_c = 0;
                            te.cur_r++;
                            if (te.cur_r >= d.h) te.scan_done = true;
                        }
                    }

                    // Pop head of act_rob if line is finished
                    if (!d.gather && te.act_rob_count > 0) {
                        u32 next_act_line = te.scan_done ? 0xffffffffu
                            : ((d.act + 4u * (te.cur_r * d.act_row_stride_w + te.cur_c * d.k + te.cur_t)) & ~31u);
                        if (te.scan_done || next_act_line != old_act_line) {
                            if (te.act_rob[te.act_rob_head].line_addr == old_act_line) {
                                te.act_rob[te.act_rob_head].valid = false;
                                te.act_rob_head = static_cast<u8>((te.act_rob_head + 1u) % 4u);
                                te.act_rob_count--;
                            }
                        }
                    }
                    // Pop head of wt_rob if line is finished (DENSE)
                    if (!d.comp && te.wt_rob_count > 0) {
                        if (!d.reuse) {
                            u32 next_p = te.cur_r * d.w + te.cur_c;
                            u32 next_wt_line = te.scan_done ? 0xffffffffu : ((d.wt + 4u * (next_p * d.k + te.cur_t)) & ~31u);
                            if (was_last_of_tile || next_wt_line != old_wt_line) {
                                if (te.wt_rob[te.wt_rob_head].line_addr == old_wt_line) {
                                    te.wt_rob[te.wt_rob_head].valid = false;
                                    te.wt_rob_head = static_cast<u8>((te.wt_rob_head + 1u) % 2u);
                                    te.wt_rob_count--;
                                }
                            }
                        } else {
                            // Reuse DENSE: pop line 0 after pixel 0 finishes tap min(7,k-1); pop line 1 after each pixel finishes tap k-1
                            if (!te.lb_hit && p == 0 && t + 1 == std::min<u32>(d.k, 8u)) {
                                te.wt_rob[te.wt_rob_head].valid = false;
                                te.wt_rob_head = static_cast<u8>((te.wt_rob_head + 1u) % 2u);
                                te.wt_rob_count--;
                            } else if (d.k > 8 && t + 1 == d.k) {
                                te.wt_rob[te.wt_rob_head].valid = false;
                                te.wt_rob_head = static_cast<u8>((te.wt_rob_head + 1u) % 2u);
                                te.wt_rob_count--;
                            }
                        }
                    }
                }
            };

            if (te.second_beat_pend) {
                // Wake sequencer runs immediately when a nonzero beat needs the array
                if (te.array_sleeping) {
                    if (te.array_wake_timer == 0) te.array_wake_timer = 3;
                    te.array_wake_timer--;
                    if (te.array_wake_timer == 0) {
                        te.array_sleeping = false;
                        te.array_inact = 0;
                    }
                } else if (!mac_backpressure && !te.mac_s1.valid && arith_en) {
                    te.mac_s1 = te.second_beat;
                    te.second_beat_pend = false;
                    array_used_mac[e] = true;
                    cycle_active_lanes += te.mac_s1.lanes_used;
                    advance_tap(1);
                }
            } else {
                u32 p = te.cur_r * d.w + te.cur_c;
                u32 aw0 = 0, ww0 = 0;
                if (get_act_word(te.cur_r, te.cur_c, te.cur_t, aw0, 0) && get_wt_word(p, te.cur_t, ww0, 0)) {
                    TapEval ev0 = eval_tap(aw0, ww0);
                    if (ev0.active_cnt > 0) {
                        // Nonzero tap! Wake sequencer runs even if downstream MAC is backpressured
                        if (te.array_sleeping) {
                            if (te.array_wake_timer == 0) te.array_wake_timer = 3;
                            te.array_wake_timer--;
                            if (te.array_wake_timer == 0) {
                                te.array_sleeping = false;
                                te.array_inact = 0;
                            }
                        } else if (!mac_backpressure && !te.mac_s1.valid && arith_en) {
                                bool first_nz = !te.pixel_had_nz;
                                te.pixel_had_nz = true;
                                bool last_tap = (te.cur_t + 1 == d.k);
                                u32 dest = d.out + 4u * p * d.out_stride_w;
                                MacBeat b0{};
                                b0.valid = true;
                                b0.has_nonzero = true;
                                b0.is_first_nz = first_nz;
                                b0.is_direct = d.direct;
                                b0.lanes_used = ev0.beat0_lanes;
                                b0.p = p;
                                b0.dest_addr = dest;
                                b0.k = d.k;
                                b0.ch_grp = d.ch_grp;
                                b0.post = d.post;
                                b0.partial_sum = ev0.beat0_sum;

                                if (ev0.active_cnt <= 2) {
                                    b0.is_last_tap = last_tap;
                                    b0.is_second_partial = false;
                                    te.mac_s1 = b0;
                                    advance_tap(1);
                                } else {
                                    b0.is_last_tap = false;
                                    b0.is_second_partial = true;
                                    te.mac_s1 = b0;
                                    // Prepare beat 1 for next cycle
                                    MacBeat b1 = b0;
                                    b1.is_first_nz = false;
                                    b1.is_last_tap = last_tap;
                                    b1.is_second_partial = false;
                                    b1.lanes_used = ev0.beat1_lanes;
                                    b1.partial_sum = ev0.beat1_sum;
                                    te.second_beat = b1;
                                    te.second_beat_pend = true;
                                }
                                array_used_mac[e] = true;
                                cycle_active_lanes += b0.lanes_used;
                                te.skip_run = 0;
                        }
                    } else {
                        // Zero tap! Same-pixel 2-tap zero-skip scanner!
                        bool skip2 = false;
                        if (te.cur_t + 1 < d.k) {
                            u32 aw1 = 0, ww1 = 0;
                            if (get_act_word(te.cur_r, te.cur_c, te.cur_t + 1, aw1, 1) && get_wt_word(p, te.cur_t + 1, ww1, 1)) {
                                TapEval ev1 = eval_tap(aw1, ww1);
                                if (ev1.active_cnt == 0) skip2 = true;
                            }
                        }
                        u32 adv = skip2 ? 2u : 1u;
                        bool finishes_pixel = (te.cur_t + adv >= d.k);
                        if (finishes_pixel) {
                            // Need to emit pixel completion (either nonzero pixel's last tap or all-zero pixel)
                            if (!te.mac_s1.valid && !mac_backpressure) {
                                u32 dest = d.out + 4u * p * d.out_stride_w;
                                MacBeat bz{};
                                bz.valid = true;
                                bz.is_zero_pixel_end = !te.pixel_had_nz;
                                bz.has_nonzero = false;
                                bz.is_first_nz = false;
                                bz.is_last_tap = true;
                                bz.is_direct = d.direct;
                                bz.lanes_used = 0;
                                bz.p = p;
                                bz.dest_addr = dest;
                                bz.k = d.k;
                                bz.ch_grp = d.ch_grp;
                                bz.post = d.post;
                                bz.partial_sum = 0;
                                te.mac_s1 = bz;
                                te.skip_run += adv;
                                advance_tap(adv);
                            }
                        } else {
                            // Mid-pixel zero-skip does NOT need MAC1 -> advances even when MAC is backpressured!
                            te.skip_run += adv;
                            advance_tap(adv);
                        }
                    }
                }
            }
        }

        // 8e. GATHER engine: 2-tap wide index inspection (idx_rob -> coal + asm_fifo)
        if (te.desc_active && te.setup_stage == 2 && te.cur.gather) {
            const auto& d = te.cur;
            u32 virt_asm_size = asm_fifo_size_start;
            // Index inspection: up to 2 taps per cycle from idx_rob head
            for (int lane = 0; lane < 2; ++lane) {
                if (te.idx_inspect_j >= d.total_taps() || virt_asm_size >= 16u) break;
                if (te.idx_rob_count == 0 || !te.idx_rob[te.idx_rob_head].ready) break;
                u32 idx_addr = d.idx + 2u * te.idx_inspect_j;
                u32 line_addr = idx_addr & ~31u;
                if (te.idx_rob[te.idx_rob_head].line_addr != line_addr) break;
                u16 raw = load_u16(te.idx_rob[te.idx_rob_head].data.data() + (idx_addr & 31u));
                if (raw == 0xffffu) {
                    te.asm_fifo.push_back({true, 0, 0});
                    virt_asm_size++;
                } else {
                    u32 r = te.idx_inspect_j / (u32(d.w) * d.k);
                    u32 off = raw & 0xfffu;
                    u32 act_addr = d.act + 4u * (r * d.act_row_stride_w + off);
                    u32 act_line = act_addr & ~31u;
                    u8 wsel = static_cast<u8>((act_addr >> 2) & 7u);
                    // Look up in 4-entry coalescing table (single slot per line_addr, max 8 merged taps)
                    int slot = -1;
                    bool line_full = false;
                    for (int s = 0; s < 4; ++s) {
                        if (te.coal[s].valid && te.coal[s].line_addr == act_line) {
                            if (coal_ref_start[s] < 8u && te.coal[s].ref_cnt < 8u) {
                                slot = s;
                            } else {
                                line_full = true;
                            }
                            break;
                        }
                    }
                    if (line_full) break; // matching line at 8-tap merge limit -> stall!
                    if (slot < 0) {
                        for (int s = 0; s < 4; ++s) {
                            if (!te.coal[s].valid) {
                                slot = s;
                                te.coal[s].valid = true;
                                te.coal[s].ready = false;
                                te.coal[s].issued = false;
                                te.coal[s].line_addr = act_line;
                                te.coal[s].ref_cnt = 0;
                                te.coal[s].alloc_seq = ++te.coal_seq_gen;
                                coal_ref_start[s] = 0;
                                break;
                            }
                        }
                    }
                    if (slot < 0) break; // coalescing table full -> stall inspection!
                    te.coal[slot].ref_cnt++;
                    coal_ref_start[slot]++;
                    te.asm_fifo.push_back({false, static_cast<u8>(slot), wsel});
                    virt_asm_size++;
                }
                te.idx_inspect_j++;
                // Pop idx_rob head if we finished all 16 halfwords of this line or end of tile
                u32 next_line = (d.idx + 2u * te.idx_inspect_j) & ~31u;
                if (te.idx_inspect_j >= d.total_taps() || next_line != line_addr) {
                    te.idx_rob[te.idx_rob_head].valid = false;
                    te.idx_rob_head = static_cast<u8>((te.idx_rob_head + 1u) % 2u);
                    te.idx_rob_count--;
                }
            }
            // Release any coalescing slots whose ref_cnt reached 0 after scanner & inspection
            for (int s = 0; s < 4; ++s) {
                if (te.coal[s].valid && te.coal[s].ref_cnt == 0) {
                    te.coal[s].valid = false;
                    te.coal[s].ready = false;
                    te.coal[s].issued = false;
                }
            }
        }

        // 8f. COMP decoder: packet decode -> dec_q (visible next cycle), background palette write pipeline, refill commit
        if (te.desc_active && te.setup_stage == 2 && te.cur.comp && !te.lb_hit) {
            auto& cs = te.comp;

            bool pal_wr_started_this_cycle = false;
            u32 q_occ = dec_q_size_start;

            // Decode packet / continue active ZRUN or SBM4 directly into dec_q (visible to scanner next cycle)
            if (cs.zrun_rem > 0) {
                u32 push = std::min<u32>(cs.zrun_rem, std::min<u32>(2u, 4u - q_occ));
                for (u32 i = 0; i < push; ++i) {
                    cs.dec_q.push_back(0u);
                    cs.zrun_rem--;
                    if (cs.rem_vecs > 0) cs.rem_vecs--;
                }
            } else if (cs.sbm_active > 0) {
                u32 take = std::min<u32>(2u, cs.sbm_bytes_left);
                cs.sbm_bytes_left = static_cast<u8>(cs.sbm_bytes_left - take);
                cs.sbm_active--;
                if (cs.sbm_active == 0 && q_occ < 4u) {
                    cs.dec_q.push_back(cs.sbm_word);
                    if (cs.rem_vecs > 0) cs.rem_vecs--;
                }
            } else if (cs.rem_vecs > 0 && cs.seg_count > 0) {
                u32 avail = comp_avail_bits(cs);
                if (avail >= 2u) {
                    u32 tag = comp_peek_bits(cs, cs.bit_pos, 2);
                    u32 pkt_bits = 0;
                    bool is_reload = false;
                    u32 sbm_mask = 0;
                    u32 sbm_pop = 0;
                    bool header_ok = true;
                    if (tag == 0) {
                        pkt_bits = 34;
                    } else if (tag == 1) {
                        pkt_bits = 6;
                    } else if (tag == 2) {
                        if (avail < 3u) header_ok = false;
                        else {
                            is_reload = (comp_peek_bits(cs, cs.bit_pos + 2, 1) != 0);
                            pkt_bits = is_reload ? 39 : 19;
                        }
                    } else {
                        if (avail < 6u) header_ok = false;
                        else {
                            sbm_mask = comp_peek_bits(cs, cs.bit_pos + 2, 4);
                            sbm_pop = static_cast<u32>(__builtin_popcount(sbm_mask));
                            pkt_bits = 6 + 8 * sbm_pop;
                        }
                    }

                    if (header_ok && avail >= pkt_bits) {
                        bool spans = (cs.bit_pos + pkt_bits > 256u);
                        if (spans && !cs.align_done) {
                            cs.align_done = true;
                        } else {
                            if (tag == 0) {
                                if (q_occ < 4u) {
                                    u32 w = comp_peek_bits(cs, cs.bit_pos + 2, 32);
                                    comp_consume_bits(cs, 34);
                                    cs.dec_q.push_back(w);
                                    cs.rem_vecs--;
                                }
                            } else if (tag == 1) {
                                u32 rlen = comp_peek_bits(cs, cs.bit_pos + 2, 4) + 1u;
                                rlen = std::min(rlen, cs.rem_vecs);
                                u32 space = 4u - q_occ;
                                if (space > 0) {
                                    comp_consume_bits(cs, 6);
                                    u32 now = std::min<u32>(rlen, std::min<u32>(2u, space));
                                    for (u32 i = 0; i < now; ++i) {
                                        cs.dec_q.push_back(0u);
                                        cs.rem_vecs--;
                                    }
                                    cs.zrun_rem = static_cast<u8>(rlen - now);
                                }
                            } else if (tag == 2 && is_reload) {
                                if (!cs.pal_wr_busy) {
                                    u8 base = static_cast<u8>(comp_peek_bits(cs, cs.bit_pos + 3, 4));
                                    for (u32 j = 0; j < 4; ++j) {
                                        cs.pal_wr_vals[j] = static_cast<i8>(comp_peek_bits(cs, cs.bit_pos + 7 + 8 * j, 8));
                                    }
                                    comp_consume_bits(cs, 39);
                                    cs.pal_wr_busy = true;
                                    cs.pal_wr_base = base;
                                    cs.pal_wr_phase = 0;
                                    for (u32 j = 0; j < 4; ++j) {
                                        cs.pal_busy_mask |= static_cast<u16>(1u << ((base + j) & 15u));
                                    }
                                    te.epoch = static_cast<u8>((te.epoch + 1u) & 15u);
                                    te.lb_cap_saw_reload = true;
                                    pal_wr_started_this_cycle = true;
                                }
                            } else if (tag == 2 && !is_reload) {
                                u8 idx[4];
                                bool busy = false;
                                for (u32 j = 0; j < 4; ++j) {
                                    idx[j] = static_cast<u8>(comp_peek_bits(cs, cs.bit_pos + 3 + 4 * j, 4));
                                    if (cs.pal_busy_mask & (1u << idx[j])) busy = true;
                                }
                                if (!busy && q_occ < 4u) {
                                    u32 w = 0;
                                    for (u32 j = 0; j < 4; ++j) {
                                        w |= (u32(static_cast<u8>(te.palette[idx[j]])) << (8 * j));
                                    }
                                    comp_consume_bits(cs, 19);
                                    cs.dec_q.push_back(w);
                                    cs.rem_vecs--;
                                }
                            } else {
                                if (sbm_pop == 0) {
                                    if (q_occ < 4u) {
                                        comp_consume_bits(cs, 6);
                                        cs.dec_q.push_back(0u);
                                        cs.rem_vecs--;
                                    }
                                } else {
                                    u32 w = 0;
                                    u32 b_off = cs.bit_pos + 6;
                                    for (u32 lane = 0; lane < 4; ++lane) {
                                        if (sbm_mask & (1u << lane)) {
                                            u32 val = comp_peek_bits(cs, b_off, 8);
                                            w |= (val << (8 * lane));
                                            b_off += 8;
                                        }
                                    }
                                    comp_consume_bits(cs, pkt_bits);
                                    cs.sbm_word = w;
                                    cs.sbm_mask = static_cast<u8>(sbm_mask);
                                    cs.sbm_bytes_left = static_cast<u8>(sbm_pop);
                                    cs.sbm_lane_cursor = 0;
                                    cs.sbm_active = static_cast<u8>((sbm_pop + 1u) / 2u);
                                }
                            }
                        }
                    }
                }
            }

            // Advance background palette write pipeline AFTER packet decode check (2 phases, 2 bytes/cycle)
            if (cs.pal_wr_busy && !pal_wr_started_this_cycle) {
                if (cs.pal_wr_phase == 0) {
                    u8 i0 = cs.pal_wr_base & 15u;
                    u8 i1 = (cs.pal_wr_base + 1u) & 15u;
                    te.palette[i0] = cs.pal_wr_vals[0];
                    te.palette[i1] = cs.pal_wr_vals[1];
                    cs.pal_busy_mask &= static_cast<u16>(~((1u << i0) | (1u << i1)));
                    cs.pal_wr_phase = 1;
                } else {
                    u8 i2 = (cs.pal_wr_base + 2u) & 15u;
                    u8 i3 = (cs.pal_wr_base + 3u) & 15u;
                    te.palette[i2] = cs.pal_wr_vals[2];
                    te.palette[i3] = cs.pal_wr_vals[3];
                    cs.pal_busy_mask &= static_cast<u16>(~((1u << i2) | (1u << i3)));
                    cs.pal_wr_busy = false;
                    cs.pal_wr_phase = 0;
                }
            }

            // Commit in-order ready refill slots into 3-segment circular buffer
            for (int tries = 0; tries < 2; ++tries) {
                if (cs.seg_count >= 3u) break;
                bool moved = false;
                for (int s = 0; s < 2; ++s) {
                    if (cs.refill[s].valid && cs.refill[s].ready && cs.refill[s].seq == cs.next_commit_seq) {
                        u8 dst_seg = static_cast<u8>((cs.seg_head + cs.seg_count) % 3u);
                        cs.seg_valid[dst_seg] = true;
                        cs.seg_data[dst_seg] = cs.refill[s].data;
                        cs.seg_count++;
                        cs.refill[s].valid = false;
                        cs.refill[s].ready = false;
                        cs.next_commit_seq++;
                        moved = true;
                        break;
                    }
                }
                if (!moved) break;
            }
        }

        // 8g. Tile array inactivity & sleep counter (threshold = 16, wake = 3)
        if (array_used_mac[e]) {
            te.array_inact = 0;
            te.array_sleeping = false;
        } else if ((te.desc_active || te.desc_offered) && !te.array_sleeping) {
            te.array_inact++;
            if (te.array_inact >= 16u) {
                te.array_sleeping = true;
            }
        }

        // 8h. Tile descriptor lifecycle: offer -> accept -> run -> drain
        if (te.desc_active) {
            if (te.setup_stage == 1) {
                // Loop buffer miss 1-cycle capture setup -> start running next cycle
                te.setup_stage = 2;
            } else if (te.setup_stage == 2) {
                // Check if descriptor finished scanning AND drained local arithmetic/reads/decoder writes
                bool reads_pending = false;
                for (const auto& r : te.act_rob) if (r.valid && !r.ready) reads_pending = true;
                for (const auto& r : te.wt_rob) if (r.valid && !r.ready) reads_pending = true;
                for (const auto& r : te.idx_rob) if (r.valid && !r.ready) reads_pending = true;
                for (const auto& c : te.coal) if (c.valid && !c.ready) reads_pending = true;
                for (const auto& rf : te.comp.refill) if (rf.valid && !rf.ready) reads_pending = true;

                bool comp_busy = te.cur.comp && !te.lb_hit && te.comp.pal_wr_busy;
                bool pipe_busy = had_pipe_busy_start || te.mac_s1.valid || te.mac_s2.valid || te.dir_wr_valid || te.second_beat_pend;
                if (te.scan_done && !reads_pending && !comp_busy && !pipe_busy) {
                    te.desc_active = false;
                    te.setup_stage = 0;
                    te.act_rob = {}; te.act_rob_count = 0;
                    te.wt_rob = {}; te.wt_rob_count = 0;
                    te.idx_rob = {}; te.idx_rob_count = 0;
                    te.coal = {}; te.asm_fifo.clear(); te.assembled_act.clear();
                    te.comp.dec_q.clear();
                }
            }
        } else {
            // If waiting for ACC drain before a DIRECT descriptor:
            if (te.wait_acc_drain) {
                bool acc_empty = te.acc_skid.empty() && !chain[e].active && !(vec_busy && vec_eng == e) &&
                                 (te.acc_commit_cnt == te.acc_upstream_cnt);
                if (acc_empty) {
                    te.wait_acc_drain = false;
                }
            }
            if (!te.wait_acc_drain) {
                if (te.desc_offered) {
                    // Check if switching to DIRECT while ACC pixels are pending
                    bool next_direct = te.fifo.front().direct;
                    bool acc_pending = (te.acc_commit_cnt < te.acc_upstream_cnt) || !te.acc_skid.empty() || chain[e].active || (vec_busy && vec_eng == e);
                    if (next_direct && acc_pending) {
                        te.wait_acc_drain = true;
                    } else {
                        te.cur = te.fifo.front();
                        te.fifo.pop_front();
                        te.desc_offered = false;
                        te.desc_active = true;
                        te.lb_hit = false;
                        te.lb_hit_slot = -1;
                        te.lb_capturing = false;
                        te.lb_cap_count = 0;
                        te.lb_cap_saw_reload = false;
                        init_tile_stream(te);
                        if (te.cur.reuse) {
                            // Check 4-slot loop buffer
                            for (int s = 0; s < 4; ++s) {
                                const auto& ls = te.loop_buf[s];
                                if (ls.valid && ls.wt == te.cur.wt && ls.k == te.cur.k && ls.comp == te.cur.comp &&
                                    (!te.cur.comp || ls.epoch == te.epoch)) {
                                    te.lb_hit = true;
                                    te.lb_hit_slot = s;
                                    te.loop_buf[s].lru_stamp = ++te.lb_lru_clock;
                                    break;
                                }
                            }
                            if (te.lb_hit) {
                                te.setup_stage = 2;
                            } else {
                                te.lb_capturing = true;
                                te.setup_stage = 2;
                            }
                        } else {
                            te.setup_stage = 2;
                        }
                        te.lb_commit_stall = false;
                    }
                } else if (!te.fifo.empty()) {
                    // Non-fall-through FIFO: offer head on this cycle, accepted next cycle
                    te.desc_offered = true;
                }
            }
        }
    }

    // =========================================================================
    // 9. DELIVER NEXT-CYCLE READ RESPONSES
    // =========================================================================
    for (const auto& resp : next_resps) {
        deliver_read_resp(resp);
    }

    // =========================================================================
    // 10. UPDATE SHARED 10-BIT ACTIVITY ACCUMULATOR & THROTTLE TIERS
    // =========================================================================
    i32 next_act = static_cast<i32>(activity) + static_cast<i32>(cycle_active_lanes) - 2;
    if (next_act < 0) next_act = 0;
    if (next_act > 1023) next_act = 1023;
    activity = static_cast<u32>(next_act);

    if (throttle_tier == 0 && activity >= 192u) throttle_tier = 1;
    else if (throttle_tier == 1 && activity >= 320u) throttle_tier = 2;
    else if (throttle_tier == 2 && activity <= 192u) throttle_tier = 1;
    else if (throttle_tier == 1 && activity <= 128u) throttle_tier = 0;

    throttle_phase = static_cast<u8>((throttle_phase + 1u) & 3u);
}

} // namespace dvp
