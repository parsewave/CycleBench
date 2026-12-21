#include "sim_mem.h"

namespace vp {

// ===================== SharedDivider =====================
void SharedDivider::reset() {
    busy = 0;
    owner = -1;
    cur = 1;
    bal.fill(0);
}

void SharedDivider::step(std::array<Core, 3>& cores) {
    if (busy > 0) {
        if (busy > 1) {
            for (int c = 0; c < 3; ++c) {
                if (c != owner && cores[c].X1_slot.valid && cores[c].X1_slot.insn.is_div &&
                    !cores[c].X1_slot.div_done) {
                    if (bal[c] < 63) ++bal[c];
                }
            }
        }
        --busy;
        if (busy == 0) {
            if (owner >= 0 && owner < 3) {
                cores[owner].X1_slot.div_done = true;
            }
            owner = -1;
        }
    }
    if (busy == 0) {
        int best_c = -1;
        int best_bal = -1;
        for (int off = 0; off < 3; ++off) {
            int c = (cur + off) % 3;
            if (cores[c].X1_slot.valid && cores[c].X1_slot.insn.is_div && !cores[c].X1_slot.div_done) {
                if (static_cast<int>(bal[c]) > best_bal) {
                    best_bal = bal[c];
                    best_c = c;
                }
            }
        }
        if (best_c >= 0) {
            uint8_t d = cores[best_c].X1_slot.div_dur;
            int nb = static_cast<int>(bal[best_c]) - static_cast<int>(d - 1);
            bal[best_c] = static_cast<uint8_t>(std::max(0, nb));
            cur = static_cast<uint8_t>((best_c + 1) % 3);
            owner = static_cast<int8_t>(best_c);
            busy = d;
        }
    }
}

// ===================== DramController =====================
void DramController::reset(std::array<uint8_t, kMemBytes>* m) {
    mem = m;
    req_skid.clear();
    batch_q.clear();
    core_batch_load.fill(0);
    write_drain_mode = false;
    bank_cursor = 0;
    for (auto& b : banks) b = DramBank{};
    data_bus_busy = 0;
    bus_dir_write = false;
    turnaround_timer = 0;
    act_hist.fill(0);
    act_hist_cnt = 0;
    act_hist_ptr = 0;
    resp_fifo.clear();
    resp_skid.clear();
    ref_timer = 0;
    ref_bank_ptr = 0;
    ref_debt.fill(0);
}

void DramController::step(uint32_t tick) {
    // 1. Advance resp_fifo -> resp_skid (1/tick, skid cap 2, avail next tick)
    if (!resp_fifo.empty() && resp_fifo.front().avail_tick <= tick && resp_skid.size() < 2) {
        DramResp rp = resp_fifo.front();
        resp_fifo.pop_front();
        rp.avail_tick = tick + 1;
        resp_skid.push_back(rp);
    }

    // 2. Data bus countdown & turnaround
    if (data_bus_busy > 0) --data_bus_busy;
    if (turnaround_timer > 0) --turnaround_timer;

    // 3. Bank command timers & completion of ops
    for (int bi = 0; bi < 4; ++bi) {
        auto& bk = banks[bi];
        if (bk.cmd_timer > 0) {
            --bk.cmd_timer;
            if (bk.cmd_timer == 0) {
                if (bk.precharging) {
                    bk.precharging = false;
                    bk.open_row = -1;
                } else if (bk.activating) {
                    bk.activating = false;
                } else if (bk.refreshing) {
                    bk.refreshing = false;
                    bk.open_row = -1;
                }
            }
        }
    }

    // 4. Staggered refresh 8-bit timer: fires at t = 128, 256, 384, ...
    if (ref_timer == 128) {
        ref_timer = 0;
        if (ref_debt[ref_bank_ptr] < 7) {
            ++ref_debt[ref_bank_ptr];
        }
        ref_bank_ptr = static_cast<uint8_t>((ref_bank_ptr + 1) & 3u);
    }
    ++ref_timer;

    // 5. Move req_skid -> batch_q (cap 6, avail next tick)
    if (!req_skid.empty() && req_skid.front().avail_tick <= tick && batch_q.size() < 6) {
        DramReq r = req_skid.front();
        req_skid.pop_front();
        r.batch_mark = true;
        r.avail_tick = tick + 1;
        batch_q.push_back(r);
        if (!r.is_write && r.orig_core < 3) ++core_batch_load[r.orig_core];
    }

    // 6. Issue at most ONE command on the DRAM command port!
    bool cmd_issued = false;

    auto can_activate = [&]() -> bool {
        if (act_hist_cnt < 4) return true;
        uint32_t oldest = act_hist[act_hist_ptr];
        return (tick - oldest) >= 16; // tFAW = 16
    };
    auto record_activate = [&]() {
        act_hist[act_hist_ptr] = tick;
        act_hist_ptr = static_cast<uint8_t>((act_hist_ptr + 1) & 3u);
        if (act_hist_cnt < 4) ++act_hist_cnt;
    };

    auto try_refresh_bank = [&](int bi, bool postpone_bus_busy) -> bool {
        auto& bk = banks[bi];
        if (bk.cmd_timer > 0 || bk.refreshing || bk.precharging || bk.activating) return false;
        if (bk.open_row >= 0) {
            if ((tick - bk.last_cas_tick) < 5) return false;
            if ((tick - bk.last_act_tick) < 8) return false;
            if (postpone_bus_busy && data_bus_busy > 0) return false;
            bk.precharging = true;
            bk.cmd_timer = 5; // tRP = 5
            return true;
        }
        bk.refreshing = true;
        bk.cmd_timer = 13; // tRFC = 13
        if (ref_debt[bi] > 0) --ref_debt[bi];
        return true;
    };

    // Urgent refresh if debt >= 2
    for (int bi = 0; bi < 4 && !cmd_issued; ++bi) {
        if (ref_debt[bi] >= 2) {
            cmd_issued = try_refresh_bank(bi, false);
        }
    }

    // Check write drain mode hysteresis in batch_q (ready entries)
    uint32_t wr_cnt = 0;
    for (const auto& r : batch_q) {
        if (r.avail_tick <= tick && r.is_write) ++wr_cnt;
    }
    if (wr_cnt >= 3) write_drain_mode = true;
    else if (wr_cnt == 0) write_drain_mode = false;

    if (!cmd_issued && !batch_q.empty()) {
        int best_idx = -1;
        int best_score = -1000000;
        for (size_t i = 0; i < batch_q.size(); ++i) {
            const auto& r = batch_q[i];
            if (r.avail_tick > tick) continue;
            const auto& bk = banks[r.bank];
            if (bk.cmd_timer > 0 || bk.refreshing || bk.precharging || bk.activating) continue;
            bool row_hit = (bk.open_row == static_cast<int16_t>(r.row));
            if (ref_debt[r.bank] >= 2) continue;
            if (ref_debt[r.bank] == 1) {
                bool can_pre_ref = (bk.open_row < 0) ||
                                   ((tick - bk.last_cas_tick) >= 5 && (tick - bk.last_act_tick) >= 8);
                if (can_pre_ref) {
                    int hits_bi = 0;
                    for (const auto& rr : batch_q) {
                        if (rr.avail_tick <= tick && rr.bank == r.bank && bk.open_row == static_cast<int16_t>(rr.row)) {
                            ++hits_bi;
                        }
                    }
                    if (!(row_hit && hits_bi >= 2)) continue;
                }
            }
            bool row_empty = (bk.open_row < 0);
            int score = 0;
            if (write_drain_mode && r.is_write) score += 1000;
            else if (!write_drain_mode && !r.is_write) score += 500;
            if (row_hit) score += 200;
            else if (row_empty) score += 100;
            if (r.batch_mark) score += 50;
            score -= static_cast<int>(i);
            score -= static_cast<int>((r.bank + 4 - bank_cursor) & 3u);
            if (score > best_score) {
                best_score = score;
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx >= 0) {
            const DramReq& r = batch_q[best_idx];
            auto& bk = banks[r.bank];
            if (bk.open_row == static_cast<int16_t>(r.row)) {
                bool dir_ok = (r.is_write == bus_dir_write) || (turnaround_timer == 0);
                if (data_bus_busy == 0 && dir_ok && (r.is_write || resp_fifo.size() < 8)) {
                    bus_dir_write = r.is_write;
                    data_bus_busy = 4; // 4-beat 16B burst on shared DRAM data bus
                    turnaround_timer = r.is_write ? 10 : 6; // 4-beat burst + tWTR(6)/tRTW(2)
                    bk.last_cas_tick = tick;
                    uint32_t byte_addr = static_cast<uint32_t>(r.line) << 4;
                    if (r.is_write) {
                        for (int b = 0; b < 16; ++b) (*mem)[byte_addr + b] = r.data[b];
                    } else {
                        DramResp resp{};
                        resp.valid = true;
                        resp.avail_tick = tick + 4; // burst takes 4 ticks
                        resp.is_write = false;
                        resp.line = r.line;
                        resp.rec_id = r.rec_id;
                        for (int b = 0; b < 16; ++b) resp.data[b] = (*mem)[byte_addr + b];
                        resp_fifo.push_back(resp);
                    }
                    if (!r.is_write && r.orig_core < 3 && core_batch_load[r.orig_core] > 0) {
                        --core_batch_load[r.orig_core];
                    }
                    bank_cursor = static_cast<uint8_t>((r.bank + 1) & 3u);
                    batch_q.erase(batch_q.begin() + best_idx);
                    cmd_issued = true;
                }
            } else if (bk.open_row < 0) {
                if (can_activate()) {
                    bk.activating = true;
                    bk.open_row = static_cast<int16_t>(r.row);
                    bk.cmd_timer = 5; // tRCD = 5
                    bk.last_act_tick = tick;
                    record_activate();
                    cmd_issued = true;
                }
            } else {
                if ((tick - bk.last_act_tick) >= 8 && (tick - bk.last_cas_tick) >= 4) {
                    bk.precharging = true;
                    bk.cmd_timer = 5; // tRP = 5
                    cmd_issued = true;
                }
            }
        }
    }

    // Idle opportunistic refresh if nothing issued and debt > 0
    for (int bi = 0; bi < 4 && !cmd_issued; ++bi) {
        if (ref_debt[bi] > 0) {
            cmd_issued = try_refresh_bank(bi, false);
        }
    }
}

// ===================== MemorySystem =====================
void MemorySystem::reset(std::array<uint8_t, kMemBytes>* m) {
    divider.reset();
    dram.reset(m);
    for (auto& cvec : dir_tx_q) {
        for (auto& q : cvec) q.clear();
    }
    for (auto& q : dir_rx_fifo) q.clear();
    dir_rx_credits.fill(2);
    dst_sel_cursor.fill(0);

    for (auto& set : l2) {
        for (auto& w : set) w = L2Way{};
    }
    psel = 512;
    bimodal_ctr = 0;
    pending.clear();
    dir_bal.fill(0);
    dir_arb_cur = 0;
    for (int i = 0; i < 4; ++i) {
        records[i] = DirMissRec{};
        records[i].rec_id = static_cast<uint8_t>(i);
    }
    wbb.clear();
    wbb_draining = false;
    for (auto& r : dir_res) r = DirResEntry{};
    starve_ctr.fill(0);

    ecc_timer = 0;
    ecc_pending = 0;
    ecc_cursor = 0;
    ecc_busy = 0;
}

int MemorySystem::find_l2_way(uint8_t set, uint8_t tag) const {
    for (int w = 0; w < 4; ++w) {
        if (l2[set][w].valid && l2[set][w].tag == tag) return w;
    }
    return -1;
}

int MemorySystem::pick_l2_victim(uint8_t set) {
    for (int w = 0; w < 4; ++w) {
        if (!l2[set][w].valid) return w;
    }
    while (true) {
        for (int w = 0; w < 4; ++w) {
            if (l2[set][w].rrpv == 3) return w;
        }
        for (int w = 0; w < 4; ++w) {
            if (l2[set][w].rrpv < 3) ++l2[set][w].rrpv;
        }
    }
}

uint8_t MemorySystem::get_l2_insert_rrpv(uint8_t set, bool is_miss_update) {
    bool is_static_leader = (set < 32) && ((set & 7u) == 0);
    bool is_bimodal_leader = (set < 32) && ((set & 7u) == 4);
    bool use_brrip = false;
    if (is_static_leader) {
        use_brrip = false;
        if (is_miss_update && psel > 0) --psel;
    } else if (is_bimodal_leader) {
        use_brrip = true;
        if (is_miss_update && psel < 1023) ++psel;
    } else {
        use_brrip = (psel < 512);
    }
    if (!use_brrip) return 2;
    uint8_t rrpv = (bimodal_ctr == 0) ? 2 : 3;
    if (is_miss_update) bimodal_ctr = static_cast<uint8_t>((bimodal_ctr + 1) & 31u);
    return rrpv;
}

bool MemorySystem::line_has_active_record(uint16_t line, int exclude_rec) const {
    for (int i = 0; i < 4; ++i) {
        if (i == exclude_rec) continue;
        if (records[i].active && (records[i].line == line || (records[i].need_victim_evict && records[i].victim_line == line))) {
            return true;
        }
    }
    return false;
}

bool MemorySystem::enqueue_dir_tx(uint32_t tick, uint8_t dst, uint8_t vc, NetMsg m) {
    if (dst >= 3 || vc >= 3) return false;
    if (dir_tx_q[dst][vc].size() >= 2) return false;
    m.avail_tick = tick + 1;
    dir_tx_q[dst][vc].push_back(m);
    return true;
}

void MemorySystem::step_crossbar(uint32_t tick, std::array<Core, 3>& cores) {
    // 4 ports (0..2 = cores, 3 = dir). Each src offers <=1 msg/tick; each dst accepts <=1 msg/tick!
    std::array<bool, 4> src_offered{};
    for (int dst = 0; dst < 4; ++dst) {
        bool accepted = false;
        if (dst == 3) {
            for (int off = 0; off < 3 && !accepted; ++off) {
                int src = (dst_sel_cursor[3] + off) % 3;
                if (src_offered[src]) continue;
                for (int vc : {2, 1, 0}) {
                    if (!cores[src].tx_q[vc].empty() &&
                        cores[src].tx_q[vc].front().avail_tick <= tick &&
                        dir_rx_credits[vc] > 0 && dir_rx_fifo[vc].size() < 2) {
                        NetMsg m = cores[src].tx_q[vc].front();
                        cores[src].tx_q[vc].pop_front();
                        m.avail_tick = tick + 1;
                        dir_rx_fifo[vc].push_back(m);
                        --dir_rx_credits[vc];
                        src_offered[src] = true;
                        dst_sel_cursor[3] = static_cast<uint8_t>((src + 1) % 3);
                        accepted = true;
                        break;
                    }
                }
            }
        } else {
            if (!src_offered[3]) {
                for (int vc : {2, 1, 0}) {
                    if (!dir_tx_q[dst][vc].empty() &&
                        dir_tx_q[dst][vc].front().avail_tick <= tick &&
                        cores[dst].rx_credits[vc] > 0 && cores[dst].rx_fifo[vc].size() < 2) {
                        NetMsg m = dir_tx_q[dst][vc].front();
                        dir_tx_q[dst][vc].pop_front();
                        m.avail_tick = tick + 1;
                        cores[dst].rx_fifo[vc].push_back(m);
                        --cores[dst].rx_credits[vc];
                        src_offered[3] = true;
                        accepted = true;
                        break;
                    }
                }
            }
        }
    }
}

void MemorySystem::step_ecc_and_dir_rx(uint32_t tick) {
    // ECC scrub 7-bit timer: fires at t = 64, 128, 192, 256, ...
    if (ecc_busy > 0) --ecc_busy;
    if (ecc_timer == 64) {
        ecc_timer = 0;
        if (ecc_pending < 7) ++ecc_pending;
    }
    ++ecc_timer;

    if (ecc_busy == 0 && ecc_pending > 0) {
        --ecc_pending;
        ecc_busy = 2; // occupies L2/Dir port for ticks t and t+1 (128, 129)
        uint8_t s = static_cast<uint8_t>((ecc_cursor >> 2) & 63u);
        uint8_t w = static_cast<uint8_t>(ecc_cursor & 3u);
        auto& line = l2[s][w];
        if (line.valid) {
            if (!line.ref && line.rrpv < 3) ++line.rrpv;
            line.ref = false;
            if (line.dirty && line.sharers == 0 && wbb.size() < 4) {
                uint16_t laddr = static_cast<uint16_t>((static_cast<uint16_t>(line.tag) << 6) | s);
                if (!line_has_active_record(laddr)) {
                    WbbEntry we{};
                    we.valid = true;
                    we.avail_tick = tick + 1;
                    we.ready = true;
                    we.line = laddr;
                    we.data = line.data;
                    wbb.push_back(we);
                    line.dirty = false;
                }
            }
        }
        ecc_cursor = static_cast<uint16_t>((ecc_cursor + 1) & 255u);
    }

    // Drain dir RX VC2 (acks/fwd responses)
    if (!dir_rx_fifo[2].empty() && dir_rx_fifo[2].front().avail_tick <= tick) {
        NetMsg m = dir_rx_fifo[2].front();
        dir_rx_fifo[2].pop_front();
        ++dir_rx_credits[2];
        if (m.rec_id < 4 && records[m.rec_id].active) {
            auto& rec = records[m.rec_id];
            if (m.kind == MsgKind::INV_ACK) {
                if (rec.waiting_victim_acks) {
                    rec.victim_inv_mask &= static_cast<uint8_t>(~(1u << m.src));
                    if (m.dirty) {
                        rec.victim_data = m.data;
                        rec.victim_data_dirty = true;
                    }
                    if (rec.victim_inv_mask == 0) {
                        rec.waiting_victim_acks = false;
                        rec.resp_avail_tick = tick + 1;
                    }
                } else if (rec.waiting_acks) {
                    rec.acks_pending &= static_cast<uint8_t>(~(1u << m.src));
                    if (m.dirty) {
                        rec.data = m.data;
                        rec.data_dirty = true;
                    }
                    if (rec.acks_pending == 0) {
                        rec.waiting_acks = false;
                        rec.delay = 3;
                        rec.resp_avail_tick = tick + 1;
                    }
                }
            } else if (m.kind == MsgKind::FWD_DATA) {
                rec.acks_pending &= static_cast<uint8_t>(~(1u << m.src));
                rec.data = m.data;
                rec.data_dirty = m.dirty;
                if (rec.acks_pending == 0) {
                    rec.waiting_acks = false;
                    rec.delay = 3;
                    rec.resp_avail_tick = tick + 1;
                }
            } else if (m.kind == MsgKind::FWD_MISS) {
                rec.acks_pending &= static_cast<uint8_t>(~(1u << m.src));
                uint8_t set = static_cast<uint8_t>(rec.line & 63u);
                uint8_t tag = static_cast<uint8_t>((rec.line >> 6) & 63u);
                int lw = find_l2_way(set, tag);
                if (lw >= 0) {
                    l2[set][lw].sharers &= static_cast<uint8_t>(~(1u << m.src));
                    rec.data = l2[set][lw].data;
                    rec.data_dirty = l2[set][lw].dirty;
                }
                if (rec.acks_pending == 0) {
                    rec.waiting_acks = false;
                    rec.delay = 3;
                    rec.resp_avail_tick = tick + 1;
                }
            }
        }
    }

    // Drain dir RX VC0 -> pending[8]
    if (!dir_rx_fifo[0].empty() && dir_rx_fifo[0].front().avail_tick <= tick && pending.size() < 8) {
        NetMsg m = dir_rx_fifo[0].front();
        dir_rx_fifo[0].pop_front();
        ++dir_rx_credits[0];
        DirPendingEntry pe{};
        pe.valid = true;
        pe.avail_tick = tick + 1;
        pe.msg = m;
        pe.age = 0;
        pe.tier = (m.kind == MsgKind::WB_PUTM) ? 0 : (m.is_pref ? 2 : 1);
        pending.push_back(pe);
    }
}

void MemorySystem::step_wbb(uint32_t tick) {
    uint32_t ready_cnt = 0;
    for (const auto& w : wbb) if (w.valid && w.ready) ++ready_cnt;
    if (wbb.size() >= 3) wbb_draining = true;
    else if (wbb.size() <= 1 && ready_cnt == 0) wbb_draining = false;

    if (!wbb.empty() && wbb.front().avail_tick <= tick && wbb.front().ready && !wbb.front().sent_to_dram) {
        if ((wbb_draining || dram.batch_q.size() <= 1) && dram.can_accept_req()) {
            WbbEntry& front = wbb.front();
            DramReq dr{};
            dr.valid = true;
            dr.avail_tick = tick + 1;
            dr.is_write = true;
            dr.line = front.line;
            dr.bank = static_cast<uint8_t>(front.line & 3u);
            dr.row = static_cast<uint16_t>((front.line >> 6) & 63u);
            dr.orig_core = 3;
            dr.data = front.data;
            dram.push_req(dr);
            wbb.pop_front();
        }
    }
    if (wbb.size() <= 1) wbb_draining = false;
}

void MemorySystem::step_directory(uint32_t tick, std::array<Core, 3>& cores) {
    (void)cores;
    for (int c = 0; c < 3; ++c) {
        if (dir_res[c].valid && dir_res[c].lease_timer > 0) --dir_res[c].lease_timer;
    }

    // 1. Absorb DRAM responses from dram.resp_skid
    if (!dram.resp_skid.empty() && dram.resp_skid.front().avail_tick <= tick) {
        DramResp resp = dram.resp_skid.front();
        dram.resp_skid.pop_front();
        if (resp.rec_id < 4 && records[resp.rec_id].active) {
            auto& rec = records[resp.rec_id];
            rec.data = resp.data;
            rec.dram_done = true;
            rec.delay = 5;
            rec.resp_avail_tick = tick + 1;
        }
    }

    // 2. Step Active Miss Records
    for (int i = 0; i < 4; ++i) {
        auto& rec = records[i];
        if (!rec.active) continue;
        if (rec.resp_avail_tick > tick) continue;

        if (rec.waiting_lease) {
            bool blocked = false;
            for (int oc = 0; oc < 3; ++oc) {
                if (oc != rec.req.orig_core && dir_res[oc].valid && dir_res[oc].line == rec.line && dir_res[oc].lease_timer > 0) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) rec.waiting_lease = false;
            else continue;
        }

        // L2 tag lookup countdown before sending Fwd/Inv or DRAM request
        if (rec.lookup_delay > 0) {
            --rec.lookup_delay;
            if (rec.lookup_delay > 0) continue;
            // lookup_delay just became 0 -> ready at tick!
            if (rec.need_fwd_or_inv) {
                rec.need_fwd_or_inv = false;
                if (rec.is_fwd_inv_write) {
                    for (uint8_t oc = 0; oc < 3; ++oc) {
                        if (rec.inv_mask & (1u << oc)) {
                            NetMsg inv{};
                            inv.valid = true;
                            inv.src = 3;
                            inv.dst = oc;
                            inv.vc = 1;
                            inv.kind = (rec.inv_dir_state == CohState::E || rec.inv_dir_state == CohState::M)
                                           ? MsgKind::FWD_GETM
                                           : MsgKind::INV;
                            inv.line = rec.line;
                            inv.orig_core = rec.req.orig_core;
                            inv.rec_id = rec.rec_id;
                            enqueue_dir_tx(tick, oc, 1, inv);
                        }
                    }
                    rec.waiting_acks = true;
                    rec.acks_pending = rec.inv_mask;
                } else if (rec.is_fwd_gets) {
                    NetMsg fwd{};
                    fwd.valid = true;
                    fwd.src = 3;
                    fwd.dst = rec.fwd_owner;
                    fwd.vc = 1;
                    fwd.kind = MsgKind::FWD_GETS;
                    fwd.line = rec.line;
                    fwd.orig_core = rec.req.orig_core;
                    fwd.rec_id = rec.rec_id;
                    enqueue_dir_tx(tick, rec.fwd_owner, 1, fwd);
                    rec.waiting_acks = true;
                    rec.acks_pending = static_cast<uint8_t>(1u << rec.fwd_owner);
                }
                continue;
            }
            if (rec.need_victim_evict && rec.victim_inv_mask != 0 && !rec.waiting_victim_acks) {
                for (uint8_t oc = 0; oc < 3; ++oc) {
                    if (rec.victim_inv_mask & (1u << oc)) {
                        NetMsg inv{};
                        inv.valid = true;
                        inv.src = 3;
                        inv.dst = oc;
                        inv.vc = 1;
                        inv.kind = MsgKind::INV;
                        inv.line = rec.victim_line;
                        inv.orig_core = rec.req.orig_core;
                        inv.rec_id = rec.rec_id;
                        enqueue_dir_tx(tick, oc, 1, inv);
                    }
                }
                rec.waiting_victim_acks = true;
                // Do NOT return/continue here: issue DramReq IN PARALLEL!
            }
        }

        // Send DramReq in parallel with victim back-invalidation!
        if (rec.need_dram && !rec.dram_sent) {
            bool wbb_hit = false;
            for (const auto& we : wbb) {
                if (we.valid && we.ready && we.line == rec.line) {
                    rec.data = we.data;
                    rec.dram_done = true;
                    rec.need_dram = false;
                    rec.delay = 5;
                    rec.resp_avail_tick = tick + 1;
                    wbb_hit = true;
                    break;
                }
            }
            if (!wbb_hit) {
                if (dram.can_accept_req()) {
                    DramReq dr{};
                    dr.valid = true;
                    dr.avail_tick = tick + 1;
                    dr.is_write = false;
                    dr.line = rec.line;
                    dr.bank = static_cast<uint8_t>(rec.line & 3u);
                    dr.row = static_cast<uint16_t>((rec.line >> 6) & 63u);
                    dr.orig_core = rec.req.orig_core;
                    dr.rec_id = rec.rec_id;
                    dram.push_req(dr);
                    rec.dram_sent = true;
                }
            }
        }

        if (rec.waiting_victim_acks) continue;
        if (rec.need_victim_evict && rec.victim_inv_mask == 0) {
            bool actual_dirty = rec.victim_dirty || rec.victim_data_dirty || l2[rec.set][rec.way].dirty;
            if (actual_dirty) {
                if (wbb.size() >= 4) {
                    rec.waiting_wbb = true;
                    continue;
                }
                WbbEntry we{};
                we.valid = true;
                we.avail_tick = tick + 1;
                we.ready = true;
                we.line = rec.victim_line;
                we.data = rec.victim_data_dirty ? rec.victim_data : l2[rec.set][rec.way].data;
                wbb.push_back(we);
            }
            l2[rec.set][rec.way] = L2Way{};
            rec.need_victim_evict = false;
            rec.waiting_wbb = false;
        }

        if (rec.waiting_acks) continue;

        if (rec.need_dram && !rec.dram_done) continue;

        if (rec.delay > 0) {
            --rec.delay;
            continue;
        }

        // Record READY to install in L2 and respond!
        uint8_t set = rec.set;
        uint8_t tag = static_cast<uint8_t>((rec.line >> 6) & 63u);
        auto& w = l2[set][rec.way];
        uint8_t req_c = rec.req.orig_core;

        if (rec.req.kind == MsgKind::SCW_REQ) {
            for (int oc = 0; oc < 3; ++oc) {
                if (oc != req_c && dir_res[oc].valid && dir_res[oc].line == rec.line) {
                    dir_res[oc].valid = false;
                    dir_res[oc].lease_timer = 0;
                    if (starve_ctr[oc] < 15) ++starve_ctr[oc];
                }
            }
            bool res_ok = dir_res[req_c].valid && dir_res[req_c].line == rec.line;
            dir_res[req_c].valid = false;
            dir_res[req_c].lease_timer = 0;
            NetMsg resp{};
            resp.valid = true;
            resp.src = 3;
            resp.dst = req_c;
            resp.vc = 2;
            resp.kind = MsgKind::SCW_RES;
            resp.line = rec.line;
            resp.scw_ok = res_ok;
            if (res_ok) {
                starve_ctr[req_c] = 0;
                w.valid = true;
                w.tag = tag;
                w.ref = true;
                w.sharers = static_cast<uint8_t>(1u << req_c);
                w.owner = req_c;
                w.dir_state = CohState::M;
                w.dirty = rec.data_dirty || w.dirty;
                resp.data = rec.data_dirty ? rec.data : w.data;
            }
            if (enqueue_dir_tx(tick, req_c, 2, resp)) {
                rec.active = false;
            }
            continue;
        }

        if (!w.valid || w.tag != tag) {
            w.valid = true;
            w.tag = tag;
            w.rrpv = rec.fill_rrpv;
            w.dirty = rec.data_dirty;
            w.ref = true;
            w.data = rec.data;
            w.sharers = 0;
            w.dir_state = CohState::I;
        } else {
            w.ref = true;
            w.rrpv = 0;
            if (rec.data_dirty) {
                w.data = rec.data;
                w.dirty = true;
            }
        }

        bool is_write = (rec.req.kind == MsgKind::GETM);
        bool is_lrw = (rec.req.kind == MsgKind::LRW_REQ);

        if (is_write) {
            for (int oc = 0; oc < 3; ++oc) {
                if (oc != req_c && dir_res[oc].valid && dir_res[oc].line == rec.line) {
                    dir_res[oc].valid = false;
                    dir_res[oc].lease_timer = 0;
                    if (starve_ctr[oc] < 15) ++starve_ctr[oc];
                }
            }
            w.sharers = static_cast<uint8_t>(1u << req_c);
            w.owner = req_c;
            w.dir_state = CohState::M;
        } else {
            w.sharers |= static_cast<uint8_t>(1u << req_c);
            if (w.sharers == (1u << req_c)) {
                w.dir_state = CohState::E;
                w.owner = req_c;
            } else {
                w.dir_state = CohState::S;
            }
            if (is_lrw) {
                dir_res[req_c].valid = true;
                dir_res[req_c].line = rec.line;
                if (starve_ctr[req_c] >= 3) {
                    dir_res[req_c].lease_timer = 20;
                }
            }
        }

        NetMsg resp{};
        resp.valid = true;
        resp.src = 3;
        resp.dst = req_c;
        resp.vc = 2;
        resp.line = rec.line;
        resp.is_pref = rec.req.is_pref;
        resp.is_lrw = is_lrw;
        resp.was_hit_reg = rec.req.was_hit_reg;
        resp.data = w.data;
        if (rec.req.was_hit_reg) {
            resp.kind = MsgKind::LRW_ACK;
        } else if (is_write) {
            resp.kind = MsgKind::DATA_M;
        } else if (rec.req.is_pref) {
            resp.kind = MsgKind::DATA_S; // Prefetches are nonbinding shared reads
            if (w.dir_state == CohState::E) w.dir_state = CohState::S;
        } else if (w.dir_state == CohState::E) {
            resp.kind = MsgKind::DATA_E;
        } else {
            resp.kind = MsgKind::DATA_S;
        }
        if (enqueue_dir_tx(tick, req_c, 2, resp)) {
            rec.active = false;
        }
    }

    // 3. Age pending entries & dynamic promotion
    for (auto& pe : pending) {
        if (pe.avail_tick > tick) continue;
        if (pe.age < 31) ++pe.age;
        if (pe.age >= 16 && pe.tier > 0) --pe.tier;
    }

    // 4. Admit from pending into L2/Dir if ECC not busy
    if (ecc_busy > 0 || pending.empty()) return;

    int best_p = -1;
    int best_tier = 99;
    int best_bal = -1;
    for (size_t idx = 0; idx < pending.size(); ++idx) {
        const auto& pe = pending[idx];
        if (pe.avail_tick > tick) continue;
        uint8_t c = pe.msg.src;
        if (pe.msg.kind == MsgKind::WB_PUTM) {
            best_p = static_cast<int>(idx);
            break;
        }
        if (line_has_active_record(pe.msg.line)) continue;
        int free_recs = 0;
        for (const auto& r : records) if (!r.active) ++free_recs;
        if (free_recs == 0) continue;
        if (pe.msg.is_pref && (free_recs <= 1 || wbb.size() >= 3)) continue;

        int bal_score = (c < 3) ? static_cast<int>(dir_bal[c]) : 0;
        if (pe.tier < best_tier || (pe.tier == best_tier && bal_score > best_bal)) {
            best_tier = pe.tier;
            best_bal = bal_score;
            best_p = static_cast<int>(idx);
        }
    }

    if (best_p < 0) return;

    DirPendingEntry pe = pending[best_p];
    if (pe.msg.kind == MsgKind::WB_PUTM) {
        uint8_t set = static_cast<uint8_t>(pe.msg.line & 63u);
        uint8_t tag = static_cast<uint8_t>((pe.msg.line >> 6) & 63u);
        int lw = find_l2_way(set, tag);
        if (lw >= 0) {
            if (l2[set][lw].sharers & (1u << pe.msg.src)) {
                l2[set][lw].data = pe.msg.data;
                l2[set][lw].dirty = true;
                l2[set][lw].sharers &= static_cast<uint8_t>(~(1u << pe.msg.src));
                if (l2[set][lw].sharers == 0) l2[set][lw].dir_state = CohState::I;
                else l2[set][lw].dir_state = CohState::S;
            }
        }
        NetMsg ack{};
        ack.valid = true;
        ack.src = 3;
        ack.dst = pe.msg.src;
        ack.vc = 2;
        ack.kind = MsgKind::WB_ACK;
        ack.line = pe.msg.line;
        if (enqueue_dir_tx(tick, pe.msg.src, 2, ack)) {
            pending.erase(pending.begin() + best_p);
        }
        return;
    }

    if (pe.msg.was_hit_reg) {
        uint8_t set = static_cast<uint8_t>(pe.msg.line & 63u);
        uint8_t tag = static_cast<uint8_t>((pe.msg.line >> 6) & 63u);
        int lw = find_l2_way(set, tag);
        if (lw >= 0) {
            uint8_t req_c = pe.msg.orig_core;
            dir_res[req_c].valid = true;
            dir_res[req_c].line = pe.msg.line;
            if (starve_ctr[req_c] >= 3) dir_res[req_c].lease_timer = 20;
            NetMsg ack{};
            ack.valid = true;
            ack.src = 3;
            ack.dst = req_c;
            ack.vc = 2;
            ack.kind = MsgKind::LRW_ACK;
            ack.line = pe.msg.line;
            if (enqueue_dir_tx(tick, req_c, 2, ack)) {
                pending.erase(pending.begin() + best_p);
            }
            return;
        }
    }

    int free_r = -1;
    for (int i = 0; i < 4; ++i) {
        if (!records[i].active) { free_r = i; break; }
    }
    if (free_r < 0) return;

    auto& rec = records[free_r];
    rec = DirMissRec{};
    rec.active = true;
    rec.rec_id = static_cast<uint8_t>(free_r);
    rec.req = pe.msg;
    rec.line = pe.msg.line;
    rec.set = static_cast<uint8_t>(pe.msg.line & 63u);
    uint8_t tag = static_cast<uint8_t>((pe.msg.line >> 6) & 63u);
    uint8_t req_c = pe.msg.orig_core;

    if (req_c < 3) {
        for (int c = 0; c < 3; ++c) {
            if (c != req_c) {
                for (const auto& op_pe : pending) {
                    if (op_pe.avail_tick <= tick && op_pe.msg.orig_core == c) {
                        if (dir_bal[c] < 63) ++dir_bal[c];
                        break;
                    }
                }
            }
        }
        dir_bal[req_c] = (dir_bal[req_c] > 0) ? static_cast<uint8_t>(dir_bal[req_c] - 1) : 0;
    }

    if (pe.msg.kind == MsgKind::GETM || pe.msg.kind == MsgKind::SCW_REQ) {
        for (int oc = 0; oc < 3; ++oc) {
            if (oc != req_c && dir_res[oc].valid && dir_res[oc].line == rec.line && dir_res[oc].lease_timer > 0) {
                rec.waiting_lease = true;
                break;
            }
        }
    }

    int lw = find_l2_way(rec.set, tag);
    if (lw >= 0) {
        rec.way = static_cast<int8_t>(lw);
        auto& way_ref = l2[rec.set][lw];
        get_l2_insert_rrpv(rec.set, false);
        bool is_write = (pe.msg.kind == MsgKind::GETM || pe.msg.kind == MsgKind::SCW_REQ);
        uint8_t other_sharers = static_cast<uint8_t>(way_ref.sharers & ~(1u << req_c));
        if (is_write && other_sharers != 0) {
            rec.lookup_delay = 2;
            rec.need_fwd_or_inv = true;
            rec.is_fwd_inv_write = true;
            rec.inv_mask = other_sharers;
            rec.inv_dir_state = way_ref.dir_state;
            rec.data = way_ref.data;
            rec.resp_avail_tick = tick + 1;
        } else if (!is_write && (way_ref.dir_state == CohState::E || way_ref.dir_state == CohState::M) && other_sharers != 0) {
            rec.lookup_delay = 2;
            rec.need_fwd_or_inv = true;
            rec.is_fwd_gets = true;
            rec.fwd_owner = way_ref.owner;
            rec.resp_avail_tick = tick + 1;
        } else {
            // Clean L2 hit directly -> +11 total
            rec.data = way_ref.data;
            rec.delay = 5;
            rec.resp_avail_tick = tick + 1;
        }
    } else {
        // L2 MISS -> pick and pin victim way!
        int vw = pick_l2_victim(rec.set);
        rec.way = static_cast<int8_t>(vw);
        rec.fill_rrpv = get_l2_insert_rrpv(rec.set, true);
        rec.lookup_delay = 2;
        if (l2[rec.set][vw].valid) {
            auto& vway = l2[rec.set][vw];
            rec.need_victim_evict = true;
            rec.victim_line = static_cast<uint16_t>((static_cast<uint16_t>(vway.tag) << 6) | rec.set);
            rec.victim_dirty = vway.dirty;
            rec.victim_inv_mask = vway.sharers;
        }
        rec.need_dram = true;
        rec.resp_avail_tick = tick + 1;
    }

    pending.erase(pending.begin() + best_p);
}

void MemorySystem::step_cores_cache(uint32_t tick, std::array<Core, 3>& cores) {
    for (int ci = 0; ci < 3; ++ci) {
        auto& c = cores[ci];

        // 0. Flush ready delayed L1D snoop reply into tx_q[2]
        if (c.pending_snoop.valid && c.pending_snoop.avail_tick <= tick && c.tx_q[2].size() < 2) {
            NetMsg s = c.pending_snoop.msg;
            s.avail_tick = tick + 1;
            c.tx_q[2].push_back(s);
            c.pending_snoop.valid = false;
        }

        // 1. Send Dirty Victim Latch WB if queued
        if (c.victim.valid && !c.victim.wb_sent && c.tx_q[0].size() < 2) {
            NetMsg wb{};
            wb.valid = true;
            wb.avail_tick = tick + 1;
            wb.src = c.id;
            wb.dst = 3;
            wb.vc = 0;
            wb.kind = MsgKind::WB_PUTM;
            wb.line = c.victim.line;
            wb.orig_core = c.id;
            wb.data = c.victim.data;
            wb.dirty = true;
            c.tx_q[0].push_back(wb);
            c.victim.wb_sent = true;
        }

        // 2. Process incoming Crossbar messages at Core (VC1 forwards/invs & VC2 responses)
        if (!c.rx_fifo[1].empty() && c.rx_fifo[1].front().avail_tick <= tick) {
            NetMsg m = c.rx_fifo[1].front();
            if (!c.pending_snoop.valid && c.tx_q[2].size() < 2) {
                c.rx_fifo[1].pop_front();
                ++c.rx_credits[1];
                int w = c.find_l1_way(m.line);
                if (m.kind == MsgKind::FWD_GETS) {
                    NetMsg resp{};
                    resp.valid = true;
                    resp.src = c.id;
                    resp.dst = 3;
                    resp.vc = 2;
                    resp.line = m.line;
                    resp.rec_id = m.rec_id;
                    if (c.victim.valid && c.victim.line == m.line) {
                        // Victim latch snoop -> 0 extra L1D SRAM delay -> +15!
                        resp.kind = MsgKind::FWD_DATA;
                        resp.data = c.victim.data;
                        resp.dirty = true;
                        resp.avail_tick = tick + 1;
                        c.tx_q[2].push_back(resp);
                    } else if (w >= 0) {
                        auto& way = c.l1d[m.line & 15u][w];
                        resp.kind = MsgKind::FWD_DATA;
                        resp.data = way.data;
                        resp.dirty = (way.state == CohState::M);
                        way.state = CohState::S;
                        c.pending_snoop.valid = true;
                        c.pending_snoop.avail_tick = tick + 1; // +1c L1D SRAM snoop -> +16!
                        c.pending_snoop.msg = resp;
                    } else {
                        resp.kind = MsgKind::FWD_MISS;
                        c.pending_snoop.valid = true;
                        c.pending_snoop.avail_tick = tick + 1;
                        c.pending_snoop.msg = resp;
                    }
                } else if (m.kind == MsgKind::FWD_GETM || m.kind == MsgKind::INV) {
                    NetMsg ack{};
                    ack.valid = true;
                    ack.src = c.id;
                    ack.dst = 3;
                    ack.vc = 2;
                    ack.kind = MsgKind::INV_ACK;
                    ack.line = m.line;
                    ack.rec_id = m.rec_id;
                    if (c.res_valid && c.res_line == m.line) {
                        c.res_valid = false;
                    }
                    if (c.victim.valid && c.victim.line == m.line) {
                        ack.data = c.victim.data;
                        ack.dirty = true;
                        c.victim.valid = false;
                        ack.avail_tick = tick + 1;
                        c.tx_q[2].push_back(ack);
                    } else if (w >= 0) {
                        auto& way = c.l1d[m.line & 15u][w];
                        ack.data = way.data;
                        ack.dirty = (way.state == CohState::M);
                        way.state = CohState::I;
                        c.pending_snoop.valid = true;
                        c.pending_snoop.avail_tick = tick + 1; // +1c L1D SRAM snoop -> +16!
                        c.pending_snoop.msg = ack;
                    } else {
                        c.pending_snoop.valid = true;
                        c.pending_snoop.avail_tick = tick + 1;
                        c.pending_snoop.msg = ack;
                    }
                }
            }
        }

        if (!c.rx_fifo[2].empty() && c.rx_fifo[2].front().avail_tick <= tick) {
            NetMsg m = c.rx_fifo[2].front();
            bool need_install = (m.kind == MsgKind::DATA_E || m.kind == MsgKind::DATA_S || m.kind == MsgKind::DATA_M);
            if (need_install && c.victim.valid && c.find_l1_way(m.line) < 0) {
                bool has_inv = false;
                for (int w = 0; w < 4; ++w) if (c.l1d[m.line & 15u][w].state == CohState::I) has_inv = true;
                if (!has_inv) {
                    goto after_rx2;
                }
            }
            c.rx_fifo[2].pop_front();
            ++c.rx_credits[2];

            if (m.kind == MsgKind::WB_ACK) {
                if (c.victim.valid && c.victim.line == m.line) {
                    c.victim.valid = false;
                }
            } else if (m.kind == MsgKind::LRW_ACK) {
                c.lrw_reg_pending = false;
            } else if (m.kind == MsgKind::SCW_RES) {
                if (c.miss.active && c.miss.is_scw && c.miss.line == m.line) {
                    c.miss.scw_ok = m.scw_ok;
                    if (m.scw_ok) {
                        c.install_l1_line(m.line, CohState::M, m.data, false, 0);
                        uint32_t off = c.miss.addr & 12u;
                        int w = c.find_l1_way(m.line);
                        if (w >= 0) {
                            auto& ld = c.l1d[m.line & 15u][w].data;
                            ld[off + 0] = static_cast<uint8_t>(c.miss.store_val & 0xFFu);
                            ld[off + 1] = static_cast<uint8_t>((c.miss.store_val >> 8) & 0xFFu);
                            ld[off + 2] = static_cast<uint8_t>((c.miss.store_val >> 16) & 0xFFu);
                            ld[off + 3] = static_cast<uint8_t>((c.miss.store_val >> 24) & 0xFFu);
                        }
                        c.fail_ctr = 0;
                    } else {
                        if (c.fail_ctr < 15) ++c.fail_ctr;
                        c.backoff_timer = static_cast<uint8_t>(std::min<uint32_t>(32, 1u << std::min<uint32_t>(5, c.fail_ctr)));
                    }
                    c.res_valid = false;
                    c.miss.active = false;
                }
            } else if (need_install) {
                CohState st = (m.kind == MsgKind::DATA_M) ? CohState::M : ((m.kind == MsgKind::DATA_E) ? CohState::E : CohState::S);
                if (m.is_pref && c.pref.pref_miss.active && c.pref.pref_miss.line == m.line) {
                    c.install_l1_line(m.line, st, m.data, true, 3);
                    c.pref.pref_miss.active = false;
                    if (c.miss.active && c.miss.is_merged_pref && c.miss.line == m.line) {
                        c.miss.active = false;
                        c.miss.is_merged_pref = false;
                        c.promote_l1(m.line & 15u, c.find_l1_way(m.line));
                    }
                } else if (c.miss.active && c.miss.line == m.line) {
                    c.install_l1_line(m.line, st, m.data, false, 2);
                    if (m.is_lrw) c.lrw_reg_pending = false;
                    if (c.miss.need_write) {
                        int w = c.find_l1_way(m.line);
                        if (w >= 0) {
                            auto& ld = c.l1d[m.line & 15u][w].data;
                            uint32_t off = c.miss.addr & 12u;
                            for (int b = 0; b < 4; ++b) {
                                if (c.miss.store_mask & (1u << b)) {
                                    ld[off + b] = static_cast<uint8_t>((c.miss.store_val >> (8 * b)) & 0xFFu);
                                }
                            }
                        }
                        if (c.miss.is_sb_drain && !c.sb.empty() && c.sb.front().line == m.line) {
                            c.sb.pop_front();
                            c.sb_drain_timer = 0;
                            if (c.sb.size() <= 1) {
                                bool has_fence_or_atom = !c.lsu_skid.empty() &&
                                    (c.lsu_skid.front().op == OP_FENCE || c.lsu_skid.front().op == OP_LRW || c.lsu_skid.front().op == OP_SCW);
                                if (!has_fence_or_atom) c.sb_draining = false;
                            }
                        }
                    }
                    c.miss.active = false;
                }
            }
        }
        after_rx2:;

        // 3. Launch pending second-line prefetch latch if pref_miss free
        if (c.pref.has_second && !c.pref.pref_miss.active && c.pref.cooldown == 0 && c.tx_q[0].size() < 2) {
            uint16_t p2 = c.pref.second_line;
            c.pref.has_second = false;
            if (p2 < 4096 && c.find_l1_way(p2) < 0 && !(c.miss.active && c.miss.line == p2) && !(c.victim.valid && c.victim.line == p2)) {
                c.pref.pref_miss.active = true;
                c.pref.pref_miss.line = p2;
                c.pref.record_issued(p2);
                NetMsg pm{};
                pm.valid = true;
                pm.avail_tick = tick + 1;
                pm.src = c.id;
                pm.dst = 3;
                pm.vc = 0;
                pm.kind = MsgKind::PREF_GETS;
                pm.line = p2;
                pm.orig_core = c.id;
                pm.is_pref = true;
                c.tx_q[0].push_back(pm);
            }
        }

        // Helper lambda to train Stride Prefetcher on non-atomic demand miss
        auto train_prefetcher = [&](uint16_t mline) {
            int matched = -1;
            int best_dist = 999;
            for (int e = 0; e < 4; ++e) {
                if (c.pref.table[e].valid) {
                    int diff = static_cast<int>(mline) - static_cast<int>(c.pref.table[e].last_line);
                    if (diff != 0 && std::abs(diff) <= 4 && std::abs(diff) < best_dist) {
                        best_dist = std::abs(diff);
                        matched = e;
                    }
                }
            }
            if (matched < 0) {
                int vw = -1;
                for (int e = 0; e < 4; ++e) {
                    if (!c.pref.table[e].valid) { vw = e; break; }
                }
                if (vw < 0) {
                    while (true) {
                        for (int e = 0; e < 4; ++e) {
                            if (c.pref.table[e].rrpv == 3) { vw = e; break; }
                        }
                        if (vw >= 0) break;
                        for (int e = 0; e < 4; ++e) {
                            if (c.pref.table[e].rrpv < 3) ++c.pref.table[e].rrpv;
                        }
                    }
                }
                c.pref.table[vw] = PrefStreamEntry{true, mline, 0, 0, 2};
                return;
            }
            auto& ent = c.pref.table[matched];
            int8_t delta = static_cast<int8_t>(static_cast<int>(mline) - static_cast<int>(ent.last_line));
            ent.last_line = mline;
            ent.rrpv = 0;
            if (ent.conf == 0) {
                ent.stride = delta;
                ent.conf = 1;
            } else if (delta == ent.stride) {
                if (ent.conf < 3) ++ent.conf;
                if (ent.conf >= 2 && c.pref.cooldown == 0 && !c.pref.pref_miss.active && c.tx_q[0].size() < 2) {
                    int pf1 = static_cast<int>(mline) + ent.stride;
                    if (pf1 >= 0 && pf1 < 4096) {
                        uint16_t u1 = static_cast<uint16_t>(pf1);
                        if (c.find_l1_way(u1) < 0 && !(c.miss.active && c.miss.line == u1) && !(c.victim.valid && c.victim.line == u1)) {
                            c.pref.pref_miss.active = true;
                            c.pref.pref_miss.line = u1;
                            c.pref.record_issued(u1);
                            NetMsg pm{};
                            pm.valid = true;
                            pm.avail_tick = tick + 1;
                            pm.src = c.id;
                            pm.dst = 3;
                            pm.vc = 0;
                            pm.kind = MsgKind::PREF_GETS;
                            pm.line = u1;
                            pm.orig_core = c.id;
                            pm.is_pref = true;
                            c.tx_q[0].push_back(pm);
                            if (c.pref.degree2) {
                                int pf2 = pf1 + ent.stride;
                                if (pf2 >= 0 && pf2 < 4096) {
                                    c.pref.has_second = true;
                                    c.pref.second_line = static_cast<uint16_t>(pf2);
                                }
                            }
                        }
                    }
                }
            } else {
                ent.conf = 0;
                ent.stride = 0;
            }
        };

        // 4. Offer M_slot -> lsu_skid
        if (!c.finished && c.M_slot.valid && c.M_slot.insn.is_mem && !c.m_in_skid && !c.m_completed) {
            bool block_lrw = (c.M_slot.insn.op == OP_LRW && c.backoff_timer > 0);
            if (!block_lrw && c.lsu_skid.size() < 2) {
                LsuSkidOp sop{};
                sop.valid = true;
                sop.op = c.M_slot.insn.op;
                uint32_t raw_addr = c.M_slot.val_a + static_cast<uint32_t>(c.M_slot.insn.simm);
                if (sop.op == OP_LDH || sop.op == OP_STH) {
                    sop.addr = raw_addr & 0xFFFEu;
                    uint32_t lane = sop.addr & 2u;
                    sop.byte_mask = static_cast<uint8_t>(0x3u << lane);
                    sop.word_val = (c.M_slot.val_b & 0xFFFFu) << (8 * lane);
                } else {
                    sop.addr = raw_addr & 0xFFFCu;
                    sop.byte_mask = 0xFu;
                    sop.word_val = c.M_slot.val_b;
                }
                sop.stay_cycles = 2; // 3 cycles minimum in M -> +2 stalls
                c.lsu_skid.push_back(sop);
                c.m_in_skid = true;
            }
        }

        // 5. Process head of lsu_skid (decrement stay_cycles ONCE per tick!)
        bool l1_busy_demand = false;
        if (!c.lsu_skid.empty()) {
            auto& op = c.lsu_skid.front();
            uint16_t line = static_cast<uint16_t>((op.addr >> 4) & 0xFFFu);
            uint32_t word_addr = op.addr & 0xFFFCu;

            if (op.op == OP_FENCE) {
                if (c.sb.empty() && !c.miss.active && !c.lrw_reg_pending) {
                    op.done = true;
                }
            } else if (op.op == OP_STW || op.op == OP_STH) {
                if (!op.issued_to_cache && c.sb.size() < 6) {
                    SbEntry e{};
                    e.valid = true;
                    e.avail_tick = tick + 1;
                    e.word_addr = word_addr;
                    e.line = line;
                    e.data = op.word_val;
                    e.byte_mask = op.byte_mask;
                    c.sb.push_back(e);
                    op.issued_to_cache = true;
                    op.done = true;
                    if (c.sb.size() >= 4) c.sb_draining = true;
                }
            } else if (op.op == OP_LDW || op.op == OP_LDH || op.op == OP_LRW) {
                if (op.op == OP_LRW && !c.sb.empty()) {
                    c.sb_draining = true;
                } else if (!op.issued_to_cache) {
                    bool partial = false;
                    bool full_fwd = false;
                    uint32_t fwd_word = 0;
                    for (int sbi = static_cast<int>(c.sb.size()) - 1; sbi >= 0; --sbi) {
                        const auto& sbe = c.sb[sbi];
                        if (sbe.word_addr == word_addr) {
                            uint8_t overlap = static_cast<uint8_t>(sbe.byte_mask & op.byte_mask);
                            if (overlap == op.byte_mask) {
                                full_fwd = true;
                                fwd_word = sbe.data;
                                break;
                            } else if (overlap != 0) {
                                partial = true;
                                break;
                            }
                        }
                    }
                    if (partial) {
                        c.sb_draining = true;
                    } else if (full_fwd) {
                        uint32_t res = fwd_word;
                        if (op.op == OP_LDH) {
                            uint32_t lane = op.addr & 2u;
                            res = (fwd_word >> (8 * lane)) & 0xFFFFu;
                        }
                        op.load_val = res;
                        op.issued_to_cache = true;
                        op.done = true;
                    } else if (c.sb_draining || c.sb.size() >= 4 || c.miss.active) {
                        if (c.sb.size() >= 4) c.sb_draining = true;
                    } else {
                        l1_busy_demand = true;
                        int w = c.find_l1_way(line);
                        if (w >= 0) {
                            auto& way = c.l1d[line & 15u][w];
                            c.promote_l1(line & 15u, w);
                            uint32_t off = word_addr & 12u;
                            uint32_t word_val = static_cast<uint32_t>(way.data[off]) |
                                                (static_cast<uint32_t>(way.data[off + 1]) << 8) |
                                                (static_cast<uint32_t>(way.data[off + 2]) << 16) |
                                                (static_cast<uint32_t>(way.data[off + 3]) << 24);
                            if (op.op == OP_LDH) {
                                uint32_t lane = op.addr & 2u;
                                word_val = (word_val >> (8 * lane)) & 0xFFFFu;
                            }
                            op.load_val = word_val;
                            if (op.op == OP_LRW) {
                                c.res_valid = true;
                                c.res_line = line;
                                if (c.tx_q[0].size() < 2) {
                                    NetMsg rm{};
                                    rm.valid = true;
                                    rm.avail_tick = tick + 1;
                                    rm.src = c.id;
                                    rm.dst = 3;
                                    rm.vc = 0;
                                    rm.kind = MsgKind::LRW_REQ;
                                    rm.line = line;
                                    rm.orig_core = c.id;
                                    rm.is_lrw = true;
                                    rm.was_hit_reg = true;
                                    c.tx_q[0].push_back(rm);
                                    c.lrw_reg_pending = true;
                                }
                            }
                            op.issued_to_cache = true;
                            op.done = true;
                        } else if (!c.miss.active && c.tx_q[0].size() < 2) {
                            if (op.op == OP_LRW) {
                                c.res_valid = true;
                                c.res_line = line;
                            }
                            if (c.pref.pref_miss.active && c.pref.pref_miss.line == line) {
                                c.miss.active = true;
                                c.miss.line = line;
                                c.miss.is_merged_pref = true;
                                c.miss.addr = op.addr;
                                c.pref.pref_miss.merged_demand = true;
                                op.issued_to_cache = true;
                                op.waiting_miss = true;
                            } else if (c.prepare_l1_miss_victim(line)) {
                                c.miss.active = true;
                                c.miss.line = line;
                                c.miss.need_write = false;
                                c.miss.is_lrw = (op.op == OP_LRW);
                                c.miss.is_scw = false;
                                c.miss.is_sb_drain = false;
                                c.miss.addr = op.addr;
                                NetMsg rm{};
                                rm.valid = true;
                                rm.avail_tick = tick + 1;
                                rm.src = c.id;
                                rm.dst = 3;
                                rm.vc = 0;
                                rm.kind = (op.op == OP_LRW) ? MsgKind::LRW_REQ : MsgKind::GETS;
                                rm.line = line;
                                rm.orig_core = c.id;
                                rm.is_lrw = (op.op == OP_LRW);
                                c.tx_q[0].push_back(rm);
                                op.issued_to_cache = true;
                                op.waiting_miss = true;
                                if (op.op != OP_LRW) train_prefetcher(line);
                            }
                        }
                    }
                } else if (op.waiting_miss && !c.miss.active) {
                    int w = c.find_l1_way(line);
                    if (w >= 0) {
                        auto& way = c.l1d[line & 15u][w];
                        uint32_t off = word_addr & 12u;
                        uint32_t word_val = static_cast<uint32_t>(way.data[off]) |
                                            (static_cast<uint32_t>(way.data[off + 1]) << 8) |
                                            (static_cast<uint32_t>(way.data[off + 2]) << 16) |
                                            (static_cast<uint32_t>(way.data[off + 3]) << 24);
                        if (op.op == OP_LDH) {
                            uint32_t lane = op.addr & 2u;
                            word_val = (word_val >> (8 * lane)) & 0xFFFFu;
                        }
                        op.load_val = word_val;
                        op.done = true;
                        op.waiting_miss = false;
                    }
                }
            } else if (op.op == OP_SCW) {
                if (!c.sb.empty()) {
                    c.sb_draining = true;
                } else if (!op.issued_to_cache) {
                    l1_busy_demand = true;
                    if (!c.res_valid || c.res_line != line) {
                        op.load_val = 1;
                        c.res_valid = false;
                        if (c.fail_ctr < 15) ++c.fail_ctr;
                        c.backoff_timer = static_cast<uint8_t>(std::min<uint32_t>(32, 1u << std::min<uint32_t>(5, c.fail_ctr)));
                        op.issued_to_cache = true;
                        op.done = true;
                    } else {
                        int w = c.find_l1_way(line);
                        if (w >= 0 && (c.l1d[line & 15u][w].state == CohState::E || c.l1d[line & 15u][w].state == CohState::M)) {
                            auto& way = c.l1d[line & 15u][w];
                            way.state = CohState::M;
                            c.promote_l1(line & 15u, w);
                            uint32_t off = word_addr & 12u;
                            way.data[off + 0] = static_cast<uint8_t>(op.word_val & 0xFFu);
                            way.data[off + 1] = static_cast<uint8_t>((op.word_val >> 8) & 0xFFu);
                            way.data[off + 2] = static_cast<uint8_t>((op.word_val >> 16) & 0xFFu);
                            way.data[off + 3] = static_cast<uint8_t>((op.word_val >> 24) & 0xFFu);
                            c.res_valid = false;
                            c.fail_ctr = 0;
                            op.load_val = 0;
                            op.issued_to_cache = true;
                            op.done = true;
                        } else if (!c.miss.active && c.tx_q[0].size() < 2) {
                            c.miss.active = true;
                            c.miss.line = line;
                            c.miss.need_write = true;
                            c.miss.is_scw = true;
                            c.miss.addr = op.addr;
                            c.miss.store_val = op.word_val;
                            c.miss.store_mask = 0xFu;
                            NetMsg sm{};
                            sm.valid = true;
                            sm.avail_tick = tick + 1;
                            sm.src = c.id;
                            sm.dst = 3;
                            sm.vc = 0;
                            sm.kind = MsgKind::SCW_REQ;
                            sm.line = line;
                            sm.orig_core = c.id;
                            sm.is_scw = true;
                            c.tx_q[0].push_back(sm);
                            op.issued_to_cache = true;
                            op.waiting_miss = true;
                        }
                    }
                } else if (op.waiting_miss && !c.miss.active) {
                    op.load_val = c.miss.scw_ok ? 0u : 1u;
                    op.done = true;
                    op.waiting_miss = false;
                }
            }

            if (op.done && op.stay_cycles == 0) {
                if (op.op != OP_STW && op.op != OP_STH && op.op != OP_FENCE) {
                    c.M_slot.result = op.load_val;
                }
                c.m_completed = true;
                c.lsu_skid.pop_front();
            } else if (op.stay_cycles > 0) {
                --op.stay_cycles;
            }
        }

        // 6. Store Buffer background / watermark drain (NEVER double-drain while SB miss in flight!)
        if (c.sb_draining && c.sb.size() <= 1) {
            bool has_fence_or_atom = !c.lsu_skid.empty() &&
                                     (c.lsu_skid.front().op == OP_FENCE || c.lsu_skid.front().op == OP_LRW || c.lsu_skid.front().op == OP_SCW);
            if (!has_fence_or_atom) c.sb_draining = false;
        }
        if (!c.sb.empty() && c.sb.front().avail_tick <= tick && !l1_busy_demand && !(c.miss.active && c.miss.is_sb_drain)) {
            auto& sbe = c.sb.front();
            int w = c.find_l1_way(sbe.line);
            if (w >= 0 && (c.l1d[sbe.line & 15u][w].state == CohState::E || c.l1d[sbe.line & 15u][w].state == CohState::M)) {
                auto& way = c.l1d[sbe.line & 15u][w];
                way.state = CohState::M;
                c.promote_l1(sbe.line & 15u, w);
                uint32_t off = sbe.word_addr & 12u;
                for (int b = 0; b < 4; ++b) {
                    if (sbe.byte_mask & (1u << b)) {
                        way.data[off + b] = static_cast<uint8_t>((sbe.data >> (8 * b)) & 0xFFu);
                    }
                }
                c.sb.pop_front();
                c.sb_drain_timer = 0;
                if (c.sb.size() <= 1) {
                    bool has_fence_or_atom = !c.lsu_skid.empty() &&
                        (c.lsu_skid.front().op == OP_FENCE || c.lsu_skid.front().op == OP_LRW || c.lsu_skid.front().op == OP_SCW);
                    if (!has_fence_or_atom) c.sb_draining = false;
                }
            } else {
                c.sb_drain_timer = 0;
                if (!c.miss.active && c.tx_q[0].size() < 2 && c.prepare_l1_miss_victim(sbe.line)) {
                    c.miss.active = true;
                    c.miss.line = sbe.line;
                    c.miss.need_write = true;
                    c.miss.is_sb_drain = true;
                    c.miss.addr = sbe.word_addr;
                    c.miss.store_val = sbe.data;
                    c.miss.store_mask = sbe.byte_mask;
                    NetMsg gm{};
                    gm.valid = true;
                    gm.avail_tick = tick + 1;
                    gm.src = c.id;
                    gm.dst = 3;
                    gm.vc = 0;
                    gm.kind = MsgKind::GETM;
                    gm.line = sbe.line;
                    gm.orig_core = c.id;
                    c.tx_q[0].push_back(gm);
                    train_prefetcher(sbe.line);
                }
            }
        }
    }
}

void MemorySystem::step(uint32_t tick, std::array<Core, 3>& cores) {
    step_cores_cache(tick, cores);
    step_crossbar(tick, cores);
    step_ecc_and_dir_rx(tick);
    step_wbb(tick);
    step_directory(tick, cores);
    dram.step(tick);
}

void MemorySystem::flush_all_dirty(std::array<Core, 3>& cores) {
    auto& mem = *dram.mem;
    for (auto& c : cores) {
        for (const auto& sbe : c.sb) {
            uint32_t off = sbe.word_addr & 12u;
            int w = c.find_l1_way(sbe.line);
            if (w >= 0 && (c.l1d[sbe.line & 15u][w].state == CohState::E || c.l1d[sbe.line & 15u][w].state == CohState::M)) {
                c.l1d[sbe.line & 15u][w].state = CohState::M;
                for (int b = 0; b < 4; ++b) {
                    if (sbe.byte_mask & (1u << b)) {
                        c.l1d[sbe.line & 15u][w].data[off + b] = static_cast<uint8_t>((sbe.data >> (8 * b)) & 0xFFu);
                    }
                }
            } else {
                uint32_t ba = sbe.word_addr;
                for (int b = 0; b < 4; ++b) {
                    if (sbe.byte_mask & (1u << b)) {
                        mem[ba + b] = static_cast<uint8_t>((sbe.data >> (8 * b)) & 0xFFu);
                    }
                }
            }
        }
        c.sb.clear();
    }
    for (uint8_t s = 0; s < 64; ++s) {
        for (int w = 0; w < 4; ++w) {
            if (l2[s][w].valid && l2[s][w].dirty) {
                uint32_t ba = ((static_cast<uint32_t>(l2[s][w].tag) << 6) | s) << 4;
                for (int b = 0; b < 16; ++b) mem[ba + b] = l2[s][w].data[b];
            }
        }
    }
    for (const auto& we : wbb) {
        if (we.valid && we.ready) {
            uint32_t ba = static_cast<uint32_t>(we.line) << 4;
            for (int b = 0; b < 16; ++b) mem[ba + b] = we.data[b];
        }
    }
    for (const auto& r : dram.batch_q) {
        if (r.valid && r.is_write) {
            uint32_t ba = static_cast<uint32_t>(r.line) << 4;
            for (int b = 0; b < 16; ++b) mem[ba + b] = r.data[b];
        }
    }
    for (const auto& c : cores) {
        if (c.victim.valid) {
            uint32_t ba = static_cast<uint32_t>(c.victim.line) << 4;
            for (int b = 0; b < 16; ++b) mem[ba + b] = c.victim.data[b];
        }
        for (uint8_t s = 0; s < 16; ++s) {
            for (int w = 0; w < 4; ++w) {
                if (c.l1d[s][w].state == CohState::M) {
                    uint32_t ba = ((static_cast<uint32_t>(c.l1d[s][w].tag) << 4) | s) << 4;
                    for (int b = 0; b < 16; ++b) mem[ba + b] = c.l1d[s][w].data[b];
                }
            }
        }
    }
}

} // namespace vp
