#include "dram.h"
#include <algorithm>

namespace vp {

void MemorySystem::reset() {
    mem.fill(0);
    wb_stage_data.fill(0);
    wb_stage_p_base = 0;
    wb_stage_fill = 0;
    port2_refill_req = DramReq{};
    for (auto& q : queue) q = QueueEntry{};
    adm_ptr = 0;
    burst_owner = -1;
    write_drain = false;
    for (auto& b : banks) b = BankState{};
    act_hist.fill(0);
    act_hist_count = 0;
    group_act_ready[0] = group_act_ready[1] = 0;
    chan_act_ready = 0;
    group_cas_ready[0] = group_cas_ready[1] = 0;
    chan_cas_ready = 0;
    rd_to_wr_ready = 0;
    wr_to_rd_ready[0] = wr_to_rd_ready[1] = 0;
    power_down = false;
    pd_wake_ready = 0;
    chan_idle_cnt = 0;
    next_refi_cycle = T_REFI_FIRST;
    ref_debt = 0;
    drain_latch = false;
    bank_cursor = 0;
    pb_round = 0;
    pb_done_mask = 0;
    ref_active_until = 0;
    for (auto& v : victim_q) v = VictimEntry{};
    trr_pending_extra = 0;
    read_pipe.clear();
    write_pipe.clear();
}

bool MemorySystem::push_wb_word(uint32_t p_base, uint8_t offset, uint32_t word) {
    if (wb_stage_fill == 4) return false;
    if (offset == 0) wb_stage_p_base = p_base;
    wb_stage_data[offset] = word;
    wb_stage_fill++;
    return true;
}

int MemorySystem::queue_count() const {
    int c = 0;
    for (const auto& q : queue) if (q.valid) ++c;
    return c;
}

bool MemorySystem::is_idle() const {
    if (wb_stage_fill > 0 || port2_refill_req.valid) return false;
    if (queue_count() > 0) return false;
    if (!read_pipe.empty() || !write_pipe.empty()) return false;
    return true;
}

bool MemorySystem::has_older_dep(int idx) const {
    const auto& me = queue[idx];
    uint32_t my_line = me.p_base >> 2;
    for (int i = 0; i < 8; ++i) {
        if (!queue[i].valid || queue[i].free_after_cycle != 0 || i == idx) continue;
        // Older entries have strictly larger age (or came earlier in same cycle -> wait: if admitted same cycle, different ports)
        if (queue[i].age > me.age && (queue[i].p_base >> 2) == my_line) {
            return true;
        }
    }
    return false;
}

void MemorySystem::record_activation(uint8_t bank, uint16_t row, uint32_t /*cycle*/) {
    auto& b = banks[bank];
    b.rolling_acts = (b.rolling_acts < 63) ? (b.rolling_acts + 1) : 63;

    int hit = -1;
    int empty = -1;
    for (int i = 0; i < 4; ++i) {
        if (b.hot_table[i].valid && b.hot_table[i].row == row) {
            hit = i;
            break;
        }
        if (!b.hot_table[i].valid && empty < 0) empty = i;
    }
    if (hit >= 0) {
        if (b.hot_table[hit].count < 127) b.hot_table[hit].count++;
    } else if (empty >= 0) {
        b.hot_table[empty] = {true, row, 1};
    } else {
        // Full-table miss decrements counts
        for (int i = 0; i < 4; ++i) {
            if (b.hot_table[i].count > 0) b.hot_table[i].count--;
            if (b.hot_table[i].count == 0) b.hot_table[i].valid = false;
        }
    }

    // Check TRR threshold: hot row count >= 8 and/or rolling_acts >= 15/16
    bool is_hot = (hit >= 0 && b.hot_table[hit].count >= 8);
    if (is_hot) {
        // Check r +/- 2 mod 512 in hot table
        uint16_t r_p2 = (row + 2) & 0x1ff;
        uint16_t r_m2 = (row + 512 - 2) & 0x1ff;
        bool ds = false;
        uint16_t ds_victim = 0;
        for (int i = 0; i < 4; ++i) {
            if (b.hot_table[i].valid && b.hot_table[i].count >= 7) {
                if (b.hot_table[i].row == r_p2) { ds = true; ds_victim = (row + 1) & 0x1ff; break; }
                if (b.hot_table[i].row == r_m2) { ds = true; ds_victim = (row + 512 - 1) & 0x1ff; break; }
            }
        }
        if (ds || b.rolling_acts >= 15) {
            for (auto& v : victim_q) {
                if (!v.valid) {
                    v = {true, bank, ds ? ds_victim : static_cast<uint16_t>((row + 1) & 0x1ff), ds};
                    break;
                }
            }
            if (ds) b.rolling_acts = 0;
        }
    }
}

void MemorySystem::tick(uint32_t cycle,
                        const DramReq& port0_req, bool& port0_accepted,
                        const DramReq& port1_req, bool& port1_accepted,
                        bool& port2_refill_accepted,
                        std::array<DramResp, 3>& out_resps) {
    port0_accepted = false;
    port1_accepted = false;
    port2_refill_accepted = false;
    for (auto& r : out_resps) r = DramResp{};

    // 1. Drain completed read & write pipelines
    for (auto it = read_pipe.begin(); it != read_pipe.end(); ) {
        if (cycle >= it->ready_cycle) {
            DramResp resp;
            resp.valid = true;
            resp.source = it->source;
            resp.p_addr = it->p_addr;
            resp.data = mem[it->p_addr];
            resp.is_last = it->is_last;
            out_resps[it->source] = resp;
            it = read_pipe.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = write_pipe.begin(); it != write_pipe.end(); ) {
        if (cycle >= it->ready_cycle) {
            uint32_t old = mem[it->p_addr];
            uint32_t nw = it->data;
            uint32_t merged = old;
            for (int b = 0; b < 4; ++b) {
                if (it->mask & (1u << b)) {
                    uint32_t bm = 0xffu << (8 * b);
                    merged = (merged & ~bm) | (nw & bm);
                }
            }
            mem[it->p_addr] = merged;
            it = write_pipe.erase(it);
        } else {
            ++it;
        }
    }

    // 2. Clear retired queue entries & age existing queue entries
    for (auto& q : queue) {
        if (q.valid && q.free_after_cycle != 0 && cycle > q.free_after_cycle) {
            q.valid = false;
            q.free_after_cycle = 0;
        }
        if (q.valid && q.free_after_cycle == 0 && q.age < 127) q.age++;
    }

    // 3. Admit new transactions from ports 0, 1, 2 (rotating admission pointer)
    int free_slots = 8 - queue_count();
    bool admitted_any = false;
    uint8_t last_adm = adm_ptr;
    for (int k = 0; k < 3 && free_slots > 0; ++k) {
        uint8_t p = (adm_ptr + k) % 3;
        DramReq req;
        bool want = false;
        if (p == 0 && port0_req.valid) { req = port0_req; want = true; }
        else if (p == 1 && port1_req.valid) { req = port1_req; want = true; }
        else if (p == 2) {
            // Port 2 offers refill or full write-back staging buffer
            if (port2_refill_req.valid) {
                req = port2_refill_req;
                want = true;
            } else if (wb_stage_fill == 4) {
                req.valid = true;
                req.source = 2;
                req.p_base = wb_stage_p_base;
                req.is_write = true;
                req.is_burst = true;
                req.mask = {0xf, 0xf, 0xf, 0xf};
                req.data = wb_stage_data;
                want = true;
            }
        }
        if (want) {
            for (int i = 0; i < 8; ++i) {
                if (!queue[i].valid) {
                    queue[i].valid = true;
                    queue[i].source = req.source;
                    queue[i].p_base = req.p_base;
                    queue[i].is_write = req.is_write;
                    queue[i].is_burst = req.is_burst;
                    queue[i].mask = req.mask;
                    queue[i].data = req.data;
                    queue[i].age = 0;
                    queue[i].beat_idx = 0;
                    queue[i].started = false;
                    queue[i].free_after_cycle = 0;
                    free_slots--;
                    admitted_any = true;
                    last_adm = p;
                    if (p == 0) port0_accepted = true;
                    else if (p == 1) port1_accepted = true;
                    else {
                        if (port2_refill_req.valid) {
                            port2_refill_req.valid = false;
                            port2_refill_accepted = true;
                        } else {
                            wb_stage_fill = 0;
                        }
                    }
                    break;
                }
            }
        }
    }
    if (admitted_any) adm_ptr = (last_adm + 1) % 3;

    // 4. Periodic refresh timer (pauses while a refresh is actively running in any bank)
    bool any_bank_ref = (cycle < ref_active_until);
    if (any_bank_ref) {
        next_refi_cycle++;
    } else if (cycle >= next_refi_cycle) {
        if (ref_debt < 7) ref_debt++;
        next_refi_cycle += T_REFI;
        if (ref_debt >= 5) drain_latch = true;
    }

    // 5. Power-down state management
    bool any_work = (queue_count() > 0) || drain_latch || !read_pipe.empty() || !write_pipe.empty();
    if (power_down) {
        if (any_work) {
            power_down = false;
            pd_wake_ready = cycle + T_XP;
            chan_idle_cnt = 0;
        }
    }

    // 6. Update open-row idle timers (increment when bank open and no pending CAS/burst for it?)
    for (int b = 0; b < 4; ++b) {
        if (banks[b].open) {
            if (banks[b].idle_timer < 63) banks[b].idle_timer++;
        } else {
            banks[b].idle_timer = 0;
        }
    }

    // Count active reads and writes (ignore entries retiring in write/read completion)
    int r_cnt = 0, w_cnt = 0;
    for (const auto& q : queue) {
        if (q.valid && q.free_after_cycle == 0) {
            if (q.is_write) w_cnt++;
            else r_cnt++;
        }
    }
    if (w_cnt >= 6) write_drain = true;
    else if (w_cnt <= 2) write_drain = false;

    // 7. Command Bus Scheduling (at most 1 command per cycle, if awake!)
    bool cmd_issued = false;
    if (!power_down && cycle >= pd_wake_ready) {
        // Check if active burst_owner is ready to issue CAS and !drain_latch (burst beats REFpb!)
        bool burst_cas_ready = false;
        if (burst_owner >= 0 && !drain_latch && queue[burst_owner].valid && queue[burst_owner].free_after_cycle == 0) {
            const auto& bq = queue[burst_owner];
            uint32_t bp = bq.p_base + bq.beat_idx;
            uint8_t bbank = (bp >> 6) & 3;
            uint16_t brow = (bp >> 8) & 0x1ff;
            uint8_t bgrp = (bbank >> 1) & 1;
            const auto& bb = banks[bbank];
            if (bb.open && bb.row == brow) {
                burst_cas_ready = (cycle >= bb.cas_ready_cycle) &&
                                  (cycle >= group_cas_ready[bgrp]) &&
                                  (cycle >= chan_cas_ready) &&
                                  (bq.is_write ? (cycle >= rd_to_wr_ready) : (cycle >= wr_to_rd_ready[bgrp]));
            }
        }

        // Check refresh first when debt > 0 (try to refresh closed banks or drain_latch)
        if (ref_debt > 0 && !burst_cas_ready) {
            // Try issuing REFpb to closed banks not yet refreshed in current round starting at bank_cursor
            for (int k = 0; k < 4; ++k) {
                uint8_t b = (bank_cursor + k) & 3;
                if (!(pb_done_mask & (1u << b)) && !banks[b].open && cycle >= banks[b].act_ready_cycle) {
                    banks[b].act_ready_cycle = cycle + T_RFC_PB;
                    ref_active_until = std::max(ref_active_until, cycle + T_RFC_PB);
                    pb_done_mask |= (1u << b);
                    bank_cursor = (b + 1) & 3;
                    pb_round++;
                    if (pb_round == 4) {
                        pb_round = 0;
                        pb_done_mask = 0;
                        if (ref_debt > 0) ref_debt--;
                        if (ref_debt == 0) drain_latch = false;
                    }
                    cmd_issued = true;
                    break;
                }
            }
        }

        // Check victim TRR refresh on closed banks
        if (!cmd_issued) {
            for (auto& v : victim_q) {
                if (v.valid && !banks[v.bank].open && cycle >= banks[v.bank].act_ready_cycle) {
                    banks[v.bank].act_ready_cycle = cycle + T_RFC_TRR;
                    v.valid = false;
                    cmd_issued = true;
                    break;
                }
            }
        }

        // Normal queue scheduling
        if (!cmd_issued && queue_count() > 0) {
            int best_idx = -1;
            int best_cmd = 0; // 1=CAS, 2=ACT, 3=PRE
            int best_score = -1;

            // Find oldest starving entry if any
            int oldest_starve = -1;
            uint8_t max_starve_age = STARVE_AGE - 1;
            for (int i = 0; i < 8; ++i) {
                if (!queue[i].valid || queue[i].free_after_cycle != 0) continue;
                if (!queue[i].started && has_older_dep(i)) continue;
                if (queue[i].age >= STARVE_AGE && queue[i].age > max_starve_age) {
                    max_starve_age = queue[i].age;
                    oldest_starve = i;
                }
            }

            auto score_entry = [&](int idx, bool is_hit, int cmd_kind) -> int {
                const auto& q = queue[idx];
                int s = 0;
                // CAS > ACT > PRE; within each kind, Read/drain > Hit > Age
                if (cmd_kind == 1) s += 100000;
                else if (cmd_kind == 2) s += 20000;
                bool want_write = (write_drain || r_cnt == 0);
                if (q.is_write == want_write) s += 10000;
                else if (!q.is_write && !write_drain) s += 10000;
                if (is_hit) s += 200;
                s += q.age;
                return s;
            };

            for (int i = 0; i < 8; ++i) {
                const auto& q = queue[i];
                if (!q.valid || q.free_after_cycle != 0) continue;
                if (!q.started && has_older_dep(i)) continue;
                if (oldest_starve >= 0 && i != oldest_starve && burst_owner != i) continue;

                uint32_t p = q.p_base + q.beat_idx;
                uint8_t bank = (p >> 6) & 3;
                uint16_t row = (p >> 8) & 0x1ff;
                uint8_t grp = (bank >> 1) & 1;
                auto& b = banks[bank];

                if (b.open && b.row == row) {
                    if (burst_owner >= 0 && burst_owner != i) continue;
                    bool cas_ok = (cycle >= b.cas_ready_cycle) &&
                                  (cycle >= group_cas_ready[grp]) &&
                                  (cycle >= chan_cas_ready);
                    if (q.is_write) {
                        cas_ok = cas_ok && (cycle >= rd_to_wr_ready);
                    } else {
                        cas_ok = cas_ok && (cycle >= wr_to_rd_ready[grp]);
                    }
                    if (cas_ok) {
                        int sc = score_entry(i, true, 1);
                        if (q.started) sc += 1000000;
                        if (sc > best_score) {
                            best_score = sc;
                            best_idx = i;
                            best_cmd = 1;
                        }
                    }
                } else if (!b.open) {
                    bool faw_ok = (act_hist_count < 4) || (cycle >= act_hist[0] + T_FAW);
                    bool act_ok = (cycle >= b.act_ready_cycle) &&
                                  (cycle >= group_act_ready[grp]) &&
                                  (cycle >= chan_act_ready) &&
                                  faw_ok;
                    if (act_ok) {
                        int sc = score_entry(i, false, 2);
                        if (sc > best_score) {
                            best_score = sc;
                            best_idx = i;
                            best_cmd = 2;
                        }
                    }
                } else {
                    bool pre_ok = (cycle >= b.pre_ready_cycle);
                    if (pre_ok) {
                        int sc = score_entry(i, false, 3);
                        if (sc > best_score) {
                            best_score = sc;
                            best_idx = i;
                            best_cmd = 3;
                        }
                    }
                }
            }

            if (best_cmd == 1) {
                auto& q = queue[best_idx];
                uint32_t p = q.p_base + q.beat_idx;
                uint8_t bank = (p >> 6) & 3;
                uint8_t grp = (bank >> 1) & 1;
                auto& b = banks[bank];

                b.idle_timer = 0;
                b.last_cas_cycle = cycle;
                group_cas_ready[grp] = cycle + T_CCD_L;
                chan_cas_ready = cycle + T_CCD_S;

                if (q.is_write) {
                    b.pre_ready_cycle = std::max(b.pre_ready_cycle, cycle + T_WR_PRE);
                    wr_to_rd_ready[grp] = std::max(wr_to_rd_ready[grp], cycle + T_WTR_L);
                    wr_to_rd_ready[grp ^ 1] = std::max(wr_to_rd_ready[grp ^ 1], cycle + T_WTR_S);
                    write_pipe.push_back({true, cycle + 1, p, q.mask[q.beat_idx], q.data[q.beat_idx]});
                } else {
                    b.pre_ready_cycle = std::max(b.pre_ready_cycle, cycle + T_RTP);
                    rd_to_wr_ready = std::max(rd_to_wr_ready, cycle + T_RTW);
                    bool last = !q.is_burst || (q.beat_idx == 3);
                    read_pipe.push_back({true, cycle + T_CL, q.source, p, last});
                }

                if (q.is_burst) {
                    q.started = true;
                    burst_owner = static_cast<int8_t>(best_idx);
                    q.beat_idx++;
                    if (q.beat_idx == 4) {
                        q.free_after_cycle = cycle + 1;
                        burst_owner = -1;
                    }
                } else {
                    q.free_after_cycle = cycle + 1;
                }
                cmd_issued = true;
            } else if (best_cmd == 2) {
                auto& q = queue[best_idx];
                uint32_t p = q.p_base + q.beat_idx;
                uint8_t bank = (p >> 6) & 3;
                uint16_t row = (p >> 8) & 0x1ff;
                uint8_t grp = (bank >> 1) & 1;
                auto& b = banks[bank];

                b.open = true;
                b.row = row;
                b.idle_timer = 0;
                b.cas_ready_cycle = cycle + T_RCD;
                b.pre_ready_cycle = cycle + T_RAS;
                b.act_ready_cycle = cycle + T_RC;
                group_act_ready[grp] = cycle + T_RRD_L;
                chan_act_ready = cycle + T_RRD_S;

                if (act_hist_count < 4) {
                    act_hist[act_hist_count++] = cycle;
                } else {
                    act_hist[0] = act_hist[1];
                    act_hist[1] = act_hist[2];
                    act_hist[2] = act_hist[3];
                    act_hist[3] = cycle;
                }
                record_activation(bank, row, cycle);
                cmd_issued = true;
            } else if (best_cmd == 3) {
                auto& q = queue[best_idx];
                uint32_t p = q.p_base + q.beat_idx;
                uint8_t bank = (p >> 6) & 3;
                auto& b = banks[bank];
                b.open = false;
                b.idle_timer = 0;
                b.act_ready_cycle = std::max(b.act_ready_cycle, cycle + T_RP);
                cmd_issued = true;
            }
        }

        // Auto-precharge idle open banks AFTER normal queue scheduling
        if (!cmd_issued) {
            for (int b = 0; b < 4; ++b) {
                if (banks[b].open && banks[b].idle_timer >= T_ROW_IDLE && cycle >= banks[b].pre_ready_cycle) {
                    bool has_hit = false;
                    for (int i = 0; i < 8; ++i) {
                        if (!queue[i].valid || queue[i].free_after_cycle != 0) continue;
                        uint32_t p = queue[i].p_base + queue[i].beat_idx;
                        if (((p >> 6) & 3u) == static_cast<uint32_t>(b) && ((p >> 8) & 0x1ffu) == banks[b].row) {
                            has_hit = true;
                            break;
                        }
                    }
                    if (!has_hit) {
                        banks[b].open = false;
                        banks[b].idle_timer = 0;
                        banks[b].act_ready_cycle = std::max(banks[b].act_ready_cycle, cycle + T_RP);
                        cmd_issued = true;
                        break;
                    }
                }
            }
        }
    }

    // 8. Check channel idle -> Power-Down entry
    if (!power_down) {
        bool all_closed = true;
        for (int b = 0; b < 4; ++b) {
            if (banks[b].open || cycle < banks[b].act_ready_cycle) {
                all_closed = false;
                break;
            }
        }
        if (all_closed && queue_count() == 0 && read_pipe.empty() && write_pipe.empty() && !drain_latch) {
            if (chan_idle_cnt < 63) chan_idle_cnt++;
            if (chan_idle_cnt >= T_CHAN_IDLE) {
                power_down = true;
            }
        } else {
            chan_idle_cnt = 0;
        }
    }
}

} // namespace vp
