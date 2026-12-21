#include "sim_mem.h"
#include <algorithm>

namespace vp {

uint32_t MemorySystem::to_phys(uint32_t byte_addr) {
    uint32_t region = byte_addr >> 28;
    uint32_t idx = (byte_addr >> 2) & 0xffffu;
    return (region == 2u) ? (0x10000u | idx) : idx;
}

void MemorySystem::reset() {
    mem_array.fill(0);
    for (int c = 0; c < 2; ++c) {
        direct_port[c] = CtrlPortOffer{};
        direct_grant[c] = false;
        direct_resp_ready[c] = false;
        direct_resp_word[c] = 0;
        cache_port[c] = CachePortSlot{};
    }
    start_queue_size = 0;
    sets.fill(CacheSet{});
    refill = CacheRefill{};
    wb_buf = WriteBackBuf{};
    miss_turn = 0;
    miss_run = 0;

    port2_wb_stage = WriteBackBuf{};
    port2_wb_fill = 0;
    port2_offer = CtrlPortOffer{};
    port2_refill_resp_ready = false;
    port2_refill_resp_word = 0;

    queue.clear();
    next_seq = 1;
    adm_ptr = 0;
    write_drain = false;
    burst_owner_seq = 0;

    banks.fill(DramBank{});
    grp_ready_act.fill(0);
    grp_ready_rd.fill(0);
    grp_ready_wr.fill(0);
    grp_ready_wtr.fill(0);
    chan_ready_rd_after_wr = 0;
    chan_ready_wr_after_rd = 0;
    chan_ready_rd_any = 0;
    chan_ready_wr_any = 0;
    act_history.clear();

    chan_idle_cnt = 0;
    power_down = false;
    wake_rem = 0;
    waking = false;

    ref_timer = 0;
    ref_debt = 0;
    ref_drain_latch = false;
    ref_bank_cursor = 0;
    ref_round.fill(0);
    ref_busy_until = 0;
    ref_all_busy_until = 0;
    bank_ref_done.fill(0);

    victim_queue.clear();
    rh_busy_until = 0;

    read_pipe.clear();
    write_pipe.clear();
}

bool MemorySystem::has_pending_work() const {
    if (!queue.empty() || !read_pipe.empty() || !write_pipe.empty()) return true;
    if (direct_port[0].valid || direct_port[1].valid || port2_offer.valid) return true;
    if (cache_port[0].busy || cache_port[1].busy || refill.active || wb_buf.active || port2_wb_stage.active) return true;
    if (!victim_queue.empty() || ref_drain_latch) return true;
    return false;
}

void MemorySystem::prepare_port_grants(bool core0_wants_direct, bool core1_wants_direct) {
    start_queue_size = queue.size();
    size_t free_slots = (start_queue_size < 8u) ? (8u - start_queue_size) : 0u;
    direct_grant[0] = false;
    direct_grant[1] = false;
    for (int step = 0; step < 3 && free_slots > 0; ++step) {
        int p = (adm_ptr + step) % 3;
        if (p == 0 && core0_wants_direct && !direct_port[0].valid) {
            direct_grant[0] = true;
            free_slots--;
        } else if (p == 1 && core1_wants_direct && !direct_port[1].valid) {
            direct_grant[1] = true;
            free_slots--;
        } else if (p == 2 && port2_offer.valid) {
            free_slots--;
        }
    }
}

bool MemorySystem::can_accept_req(int core, uint32_t word_addr) const {
    uint32_t region = word_addr >> 28;
    if (region == 1u) {
        return !cache_port[core].busy;
    } else if (region == 2u) {
        return direct_grant[core];
    }
    return true;
}

bool MemorySystem::send_read(int core, uint32_t word_addr) {
    uint32_t region = word_addr >> 28;
    uint32_t p = to_phys(word_addr);
    if (region == 1u) {
        if (cache_port[core].busy) return false;
        cache_port[core] = CachePortSlot{};
        cache_port[core].busy = true;
        cache_port[core].is_write = false;
        cache_port[core].p_addr = p;
        cache_port[core].stage = 0;
        return true;
    } else if (region == 2u) {
        if (direct_port[core].valid) return false;
        direct_port[core] = CtrlPortOffer{};
        direct_port[core].valid = true;
        direct_port[core].is_write = false;
        direct_port[core].is_burst = false;
        direct_port[core].p_addr = p;
        return true;
    }
    return false;
}

bool MemorySystem::send_write(int core, uint32_t word_addr, uint8_t mask, uint32_t data) {
    uint32_t region = word_addr >> 28;
    uint32_t p = to_phys(word_addr);
    if (region == 1u) {
        if (cache_port[core].busy) return false;
        cache_port[core] = CachePortSlot{};
        cache_port[core].busy = true;
        cache_port[core].is_write = true;
        cache_port[core].p_addr = p;
        cache_port[core].mask = mask;
        cache_port[core].data = data;
        cache_port[core].stage = 0;
        return true;
    } else if (region == 2u) {
        if (direct_port[core].valid) return false;
        direct_port[core] = CtrlPortOffer{};
        direct_port[core].valid = true;
        direct_port[core].is_write = true;
        direct_port[core].is_burst = false;
        direct_port[core].p_addr = p;
        direct_port[core].masks[0] = mask;
        direct_port[core].data[0] = data;
        return true;
    }
    return false;
}

bool MemorySystem::poll_read_resp(int core, uint32_t& out_word) {
    if (cache_port[core].resp_ready) {
        out_word = cache_port[core].resp_word;
        cache_port[core].resp_ready = false;
        cache_port[core].busy = false;
        return true;
    }
    if (direct_resp_ready[core]) {
        out_word = direct_resp_word[core];
        direct_resp_ready[core] = false;
        return true;
    }
    return false;
}

int MemorySystem::find_way(uint32_t set_idx, uint32_t tag) const {
    const auto& s = sets[set_idx];
    for (int w = 0; w < 4; ++w) {
        if (s.ways[w].valid && s.ways[w].tag == tag) return w;
    }
    return -1;
}

uint32_t MemorySystem::select_victim_way(uint32_t set_idx) const {
    const auto& s = sets[set_idx];
    for (uint32_t w = 0; w < 4; ++w) {
        if (!s.ways[w].valid) return w;
    }
    if ((s.plru & 1u) == 0u) {
        return ((s.plru & 2u) == 0u) ? 0u : 1u;
    } else {
        return ((s.plru & 4u) == 0u) ? 2u : 3u;
    }
}

void MemorySystem::update_plru(uint32_t set_idx, uint32_t way) {
    auto& p = sets[set_idx].plru;
    if (way < 2u) {
        p |= 1u; // point root right
        if (way == 0u) p |= 2u; else p &= static_cast<uint8_t>(~2u);
    } else {
        p &= static_cast<uint8_t>(~1u); // point root left
        if (way == 2u) p |= 4u; else p &= static_cast<uint8_t>(~4u);
    }
}

bool MemorySystem::conflicts_with_wb(uint32_t base_p) const {
    if (wb_buf.active && wb_buf.base_p == base_p) return true;
    if (port2_wb_stage.active && port2_wb_stage.base_p == base_p) return true;
    if (port2_offer.valid && port2_offer.is_write && port2_offer.p_addr == base_p) return true;
    for (const auto& q : queue) {
        if (q.source == 2 && q.is_write && (q.p_addr & ~3u) == base_p) return true;
    }
    return false;
}

void MemorySystem::finish_cache_slot(int c) {
    auto& slot = cache_port[c];
    uint32_t set_idx = (slot.p_addr >> 2) & 7u;
    uint32_t tag = (slot.p_addr >> 5) & 0x7ffu;
    uint32_t off = slot.p_addr & 3u;
    int way = find_way(set_idx, tag);
    if (way < 0) return;
    auto& w = sets[set_idx].ways[way];
    update_plru(set_idx, static_cast<uint32_t>(way));
    if (slot.is_write) {
        uint32_t old = w.words[off];
        for (int b = 0; b < 4; ++b) {
            if ((slot.mask >> b) & 1u) {
                uint32_t sh = static_cast<uint32_t>(b * 8);
                old = (old & ~(0xffu << sh)) | (slot.data & (0xffu << sh));
            }
        }
        w.words[off] = old;
        w.dirty = true;
        slot.busy = false;
    } else {
        slot.resp_word = w.words[off];
        slot.resp_ready = true;
    }
}

void MemorySystem::tick_cache(uint32_t /*cycle*/) {
    // stage mapping:
    // 0 = fresh (lookup on this cycle -> hit finishes immediately, miss -> stage 1)
    // 1 = missed (wait for miss arbiter -> stage 2 + refill.active)
    // 2 = refill in progress (waiting for 4 words -> stage 3)
    // 3 = refill complete (finish_cache_slot + release refill.active)

    // 1. Complete refill-finished slots (stage == 3) and release refill engine
    for (int c = 0; c < 2; ++c) {
        if (cache_port[c].busy && cache_port[c].stage == 3) {
            finish_cache_slot(c);
            if (refill.active && refill.core == c) {
                refill.active = false;
            }
        }
    }

    // 2. If refill is active and needs Port 2 request issued, offer it now (k_pre = 2: c lookup -> c+1 arb -> c+2 offer/admit)
    if (refill.active && !refill.req_sent && !port2_offer.valid) {
        port2_offer.valid = true;
        port2_offer.is_write = false;
        port2_offer.is_burst = true;
        port2_offer.p_addr = refill.base_p;
        refill.req_sent = true;
    }

    // 3. Stream WB buffer into Port 2 WB staging buffer (1 word/cycle), offer when staged
    if (port2_wb_stage.active && !port2_offer.valid) {
        port2_offer.valid = true;
        port2_offer.is_write = true;
        port2_offer.is_burst = true;
        port2_offer.p_addr = port2_wb_stage.base_p;
        for (int i = 0; i < 4; ++i) {
            port2_offer.masks[i] = 0xfu;
            port2_offer.data[i] = port2_wb_stage.words[i];
        }
        port2_wb_stage.active = false;
        port2_wb_fill = 0;
    }
    if (wb_buf.active && !port2_wb_stage.active) {
        if (port2_wb_fill == 0) {
            port2_wb_stage.base_p = wb_buf.base_p;
        }
        port2_wb_stage.words[port2_wb_fill] = wb_buf.words[wb_buf.sent_count];
        wb_buf.sent_count++;
        port2_wb_fill++;
        if (wb_buf.sent_count == 4) {
            wb_buf.active = false;
            port2_wb_stage.active = true;
        }
    }

    // 4. Advance refill word stream (port2_refill_resp_ready arrived at end of previous cycle's controller tick)
    if (port2_refill_resp_ready && refill.active) {
        refill.words[refill.recv_count++] = port2_refill_resp_word;
        port2_refill_resp_ready = false;
        if (refill.recv_count == 4) {
            auto& way = sets[refill.set].ways[refill.way];
            way.valid = true;
            way.dirty = false;
            way.tag = refill.tag;
            way.words = refill.words;
            cache_port[refill.core].stage = 3;
            int other = 1 - refill.core;
            if (cache_port[other].busy && cache_port[other].stage == 1) {
                uint32_t os = (cache_port[other].p_addr >> 2) & 7u;
                uint32_t ot = (cache_port[other].p_addr >> 5) & 0x7ffu;
                if (os == refill.set && ot == refill.tag) {
                    cache_port[other].stage = 3;
                }
            }
        }
    }

    // 5. Arbiter for slots ALREADY in stage == 1 (from prior cycle miss)
    std::array<bool, 2> waiting_arb{false, false};
    for (int c = 0; c < 2; ++c) {
        if (cache_port[c].busy && cache_port[c].stage == 1) {
            waiting_arb[c] = true;
        }
    }
    if (!refill.active) {
        bool c0 = waiting_arb[0];
        bool c1 = waiting_arb[1];
        int winner = -1;
        if (c0 && c1) {
            winner = miss_turn;
            miss_turn = 1 - miss_turn;
        } else if (c0) {
            winner = 0;
            miss_turn = 1;
        } else if (c1) {
            winner = 1;
            miss_turn = 0;
        }
        if (winner >= 0) {
            auto& slot = cache_port[winner];
            uint32_t set_idx = (slot.p_addr >> 2) & 7u;
            uint32_t tag = (slot.p_addr >> 5) & 0x7ffu;
            uint32_t vway = select_victim_way(set_idx);
            const auto& v = sets[set_idx].ways[vway];
            bool need_wb = (v.valid && v.dirty);
            if (!need_wb || (!wb_buf.active && !port2_wb_stage.active)) {
                if (need_wb) {
                    wb_buf.active = true;
                    wb_buf.base_p = (v.tag << 5) | (set_idx << 2);
                    wb_buf.sent_count = 0;
                    wb_buf.words = v.words;
                }
                sets[set_idx].ways[vway].valid = false;
                sets[set_idx].ways[vway].dirty = false;
                refill.active = true;
                refill.core = winner;
                refill.set = set_idx;
                refill.way = vway;
                refill.tag = tag;
                refill.base_p = slot.p_addr & ~3u;
                refill.req_sent = false;
                refill.recv_count = 0;
                slot.stage = 2;
            }
        }
    }

    // 6. Lookup fresh slots (stage == 0): hits complete immediately at end of this cycle; misses enter stage 1
    for (int c = 0; c < 2; ++c) {
        auto& slot = cache_port[c];
        if (slot.busy && slot.stage == 0) {
            uint32_t base_p = slot.p_addr & ~3u;
            if (conflicts_with_wb(base_p)) {
                continue; // stall in stage 0 while WB line drains
            }
            uint32_t set_idx = (slot.p_addr >> 2) & 7u;
            uint32_t tag = (slot.p_addr >> 5) & 0x7ffu;
            int way = find_way(set_idx, tag);
            if (way >= 0) {
                finish_cache_slot(c);
            } else {
                slot.stage = 1; // miss -> enters miss arbiter next cycle
            }
        }
    }
}

void MemorySystem::record_activation(int b, uint32_t row, uint32_t /*cycle*/) {
    auto& bk = banks[b];
    if (bk.rolling_act < 63u) bk.rolling_act++;

    // Hot-row table lookup (4 entries)
    int found = -1;
    int empty = -1;
    for (int i = 0; i < 4; ++i) {
        if (bk.hot_table[i].valid && bk.hot_table[i].row == row) {
            found = i;
            break;
        }
        if (!bk.hot_table[i].valid && empty < 0) empty = i;
    }
    if (found >= 0) {
        if (bk.hot_table[found].count < 127u) bk.hot_table[found].count++;
    } else if (empty >= 0) {
        bk.hot_table[empty] = HotRowEntry{true, row, 1};
    } else {
        // Full-table miss: decrement counts (Misra-Gries)
        for (int i = 0; i < 4; ++i) {
            if (bk.hot_table[i].count > 0) {
                bk.hot_table[i].count--;
                if (bk.hot_table[i].count == 0) {
                    bk.hot_table[i].valid = false;
                }
            }
        }
    }
}

void MemorySystem::tick_controller(uint32_t cycle) {
    // 1. Drain Read and Write pipelines
    for (size_t i = 0; i < read_pipe.size();) {
        if (read_pipe[i].ready_cycle <= cycle) {
            const auto& r = read_pipe[i];
            if (r.source == 0) {
                direct_resp_word[0] = r.word;
                direct_resp_ready[0] = true;
            } else if (r.source == 1) {
                direct_resp_word[1] = r.word;
                direct_resp_ready[1] = true;
            } else {
                port2_refill_resp_word = r.word;
                port2_refill_resp_ready = true;
            }
            read_pipe.erase(read_pipe.begin() + static_cast<long>(i));
        } else {
            ++i;
        }
    }

    for (size_t i = 0; i < write_pipe.size();) {
        if (write_pipe[i].commit_cycle <= cycle) {
            const auto& wp = write_pipe[i];
            uint32_t old = mem_array[wp.p_addr];
            for (int b = 0; b < 4; ++b) {
                if ((wp.mask >> b) & 1u) {
                    uint32_t sh = static_cast<uint32_t>(b * 8);
                    old = (old & ~(0xffu << sh)) | (wp.word & (0xffu << sh));
                }
            }
            mem_array[wp.p_addr] = old;
            write_pipe.erase(write_pipe.begin() + static_cast<long>(i));
        } else {
            ++i;
        }
    }

    // 2. Age existing queue entries
    for (auto& q : queue) {
        if (q.age < 127u) q.age++;
    }

    // 3. Update write_drain hysteresis before scheduling (admit happens after scheduling so new requests take 1 cycle!)
    uint32_t wcnt = 0;
    for (const auto& q : queue) {
        if (q.is_write) wcnt++;
    }
    if (!write_drain && wcnt >= cfg.wd_high) write_drain = true;
    else if (write_drain && wcnt <= cfg.wd_low) write_drain = false;

    // 4. Refresh timer (active even during power-down!)
    ref_timer++;
    if (ref_timer >= cfg.tREFI) {
        ref_timer = 0;
        if (ref_debt < 7u) ref_debt++;
        if (ref_debt >= 4u) ref_drain_latch = true;
    }

    // 5. Power-down & wake-up handling
    bool has_work = !queue.empty() || !read_pipe.empty() || !write_pipe.empty() || ref_drain_latch
                    || direct_port[0].valid || direct_port[1].valid || port2_offer.valid;
    if (power_down) {
        if (has_work) {
            power_down = false;
            waking = true;
            wake_rem = cfg.tXP;
            // Admit below before returning!
        } else {
            return;
        }
    } else if (waking) {
        if (wake_rem > 0) {
            wake_rem--;
        } else {
            waking = false;
        }
    }

    // 6. Open-row idle timer -> auto-precharge
    bool cmd_sent = false;
    bool allow_cmd = !waking && (cycle >= ref_all_busy_until);

    bool all_closed = true;
    for (int b = 0; b < 4; ++b) {
        if (banks[b].open) all_closed = false;
    }

    if (allow_cmd && ref_debt > 0 && (ref_drain_latch || all_closed) && cycle >= ref_busy_until) {
        if (!all_closed) {
            for (int b = 0; b < 4; ++b) {
                if (banks[b].open && cycle >= banks[b].ready_pre) {
                    banks[b].open = false;
                    banks[b].ready_act = std::max(banks[b].ready_act, cycle + cfg.tRP);
                    banks[b].ready_ref = std::max(banks[b].ready_ref, cycle + cfg.tRP);
                    cmd_sent = true;
                    break;
                }
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                int bk = (ref_bank_cursor + i) & 3;
                banks[bk].ready_act = std::max(banks[bk].ready_act, cycle + cfg.tRFCsb + static_cast<uint32_t>(i));
                banks[bk].ready_ref = std::max(banks[bk].ready_ref, cycle + cfg.tRFCsb + static_cast<uint32_t>(i));
            }
            ref_busy_until = cycle + cfg.tRFCsb;
            ref_debt--;
            if (ref_debt == 0) ref_drain_latch = false;
            chan_idle_cnt = 0;
            cmd_sent = true;
        }
    }

    // Check open-row idle auto-precharge
    if (allow_cmd && !cmd_sent) {
        for (int b = 0; b < 4; ++b) {
            if (banks[b].open) {
                banks[b].open_idle++;
                if (banks[b].open_idle >= cfg.open_row_idle && cycle >= banks[b].ready_pre) {
                    bool has_hit = false;
                    for (const auto& q : queue) {
                        uint32_t qb = (q.p_addr >> 6) & 3u;
                        uint32_t qr = (q.p_addr >> 8) & 0x1ffu;
                        if (qb == static_cast<uint32_t>(b) && qr == banks[b].open_row) {
                            has_hit = true;
                            break;
                        }
                    }
                    if (!has_hit) {
                        banks[b].open = false;
                        banks[b].ready_act = std::max(banks[b].ready_act, cycle + cfg.tRP);
                        banks[b].ready_ref = std::max(banks[b].ready_ref, cycle + cfg.tRP);
                        cmd_sent = true;
                        break;
                    }
                }
            }
        }
    }

    // 7. Command Bus Scheduling from 8-entry Queue
    if (allow_cmd && !cmd_sent && !queue.empty()) {
        // Check same-line dependency for each queue entry
        std::array<bool, 8> dep_blocked{};
        for (size_t i = 0; i < queue.size(); ++i) {
            uint32_t line_i = queue[i].p_addr >> 2;
            for (size_t j = 0; j < i; ++j) {
                if ((queue[j].p_addr >> 2) == line_i) {
                    dep_blocked[i] = true;
                    break;
                }
            }
        }

        auto col_ready = [&](const QueueEntry& qe) -> bool {
            uint32_t b = (qe.p_addr >> 6) & 3u;
            uint32_t g = b >> 1;
            uint32_t r = (qe.p_addr >> 8) & 0x1ffu;
            if (!banks[b].open || banks[b].open_row != r) return false;
            if (cycle < banks[b].ready_col) return false;
            if (qe.is_write) {
                if (cycle < grp_ready_wr[g] || cycle < chan_ready_wr_any || cycle < chan_ready_wr_after_rd) return false;
            } else {
                if (cycle < grp_ready_rd[g] || cycle < chan_ready_rd_any || cycle < chan_ready_rd_after_wr || cycle < grp_ready_wtr[g]) return false;
            }
            return true;
        };

        auto act_ready = [&](const QueueEntry& qe) -> bool {
            uint32_t b = (qe.p_addr >> 6) & 3u;
            uint32_t g = b >> 1;
            if (banks[b].open) return false;
            if (cycle < banks[b].ready_act || cycle < grp_ready_act[g]) return false;
            if (act_history.size() >= 4 && cycle < act_history.front() + cfg.tFAW) return false;
            return true;
        };

        auto pre_ready = [&](const QueueEntry& qe) -> bool {
            uint32_t b = (qe.p_addr >> 6) & 3u;
            uint32_t r = (qe.p_addr >> 8) & 0x1ffu;
            if (!banks[b].open || banks[b].open_row == r) return false;
            if (cycle < banks[b].ready_pre) return false;
            // Don't precharge if an older/ready row-hit in this bank is eligible
            for (size_t k = 0; k < queue.size(); ++k) {
                if (!dep_blocked[k] && ((queue[k].p_addr >> 6) & 3u) == b &&
                    ((queue[k].p_addr >> 8) & 0x1ffu) == banks[b].open_row) {
                    return false;
                }
            }
            return true;
        };

        // Deeply starved (age >= 32) active row-hit entry reserves command/bus turn against non-matching COL
        bool has_deep_starved_open_wr = false;
        bool has_deep_starved_open_rd = false;
        for (size_t k = 0; k < queue.size(); ++k) {
            if (dep_blocked[k]) continue;
            if (burst_owner_seq != 0 && queue[k].seq != burst_owner_seq) continue;
            uint32_t kb = (queue[k].p_addr >> 6) & 3u;
            uint32_t kr = (queue[k].p_addr >> 8) & 0x1ffu;
            if (queue[k].age >= 32u && banks[kb].open && banks[kb].open_row == kr) {
                if (queue[k].is_write) has_deep_starved_open_wr = true;
                else has_deep_starved_open_rd = true;
            }
        }

        // Pick best eligible command:
        // Priority: 1. Burst owner col; 2. Starved age col/act/pre; 3. Mode-matching (read vs write_drain) col hits -> closed act -> conflict pre; 4. Opposite mode if available!
        int best_idx = -1;
        int best_kind = 0; // 1=COL, 2=ACT, 3=PRE
        int best_score = -1;

        for (size_t i = 0; i < queue.size(); ++i) {
            if (dep_blocked[i]) continue;
            const auto& qe = queue[i];
            if (burst_owner_seq != 0 && qe.seq != burst_owner_seq) continue;
            if (!qe.is_write && qe.age < 32u && has_deep_starved_open_wr) continue;
            if (qe.is_write && qe.age < 32u && has_deep_starved_open_rd) continue;

            int kind = 0;
            if (col_ready(qe)) kind = 1;
            else if (act_ready(qe)) kind = 2;
            else if (pre_ready(qe)) kind = 3;
            if (kind == 0) continue;

            bool mode_match = (write_drain == qe.is_write);
            bool starved = (qe.age >= cfg.age_limit);
            int score = 0;
            if (qe.seq == burst_owner_seq) score += 100000;
            if (starved) score += 10000;
            if (kind == 1) score += 3000;
            if (mode_match) score += 1000;
            if (kind == 2) score += 200;
            else if (kind == 3) score += 100;
            score += static_cast<int>(qe.age);

            if (score > best_score) {
                best_score = score;
                best_idx = static_cast<int>(i);
                best_kind = kind;
            }
        }

        if (best_idx >= 0) {
            auto& qe = queue[static_cast<size_t>(best_idx)];
            uint32_t b = (qe.p_addr >> 6) & 3u;
            uint32_t g = b >> 1;
            uint32_t r = (qe.p_addr >> 8) & 0x1ffu;

            if (best_kind == 1) { // COL (RD or WR)
                uint32_t beat_p = qe.p_addr + qe.beat_idx;
                banks[b].open_idle = 0;
                if (qe.is_write) {
                    write_pipe.push_back(WritePipeItem{cycle + cfg.tWL, beat_p, qe.masks[qe.beat_idx], qe.data[qe.beat_idx]});
                    banks[b].ready_pre = std::max(banks[b].ready_pre, cycle + cfg.tWR);
                    grp_ready_wr[g] = std::max(grp_ready_wr[g], cycle + cfg.tCCD_L);
                    grp_ready_wr[1 - g] = std::max(grp_ready_wr[1 - g], cycle + cfg.tCCD_S);
                    chan_ready_wr_any = std::max(chan_ready_wr_any, cycle + cfg.tCCD_S);
                    grp_ready_wtr[g] = std::max(grp_ready_wtr[g], cycle + cfg.tWTR_L);
                    chan_ready_rd_after_wr = std::max(chan_ready_rd_after_wr, cycle + cfg.tWTR_S);
                } else {
                    read_pipe.push_back(ReadPipeItem{cycle + cfg.tRL, qe.source, mem_array[beat_p], qe.beat_idx, qe.is_burst});
                    banks[b].ready_pre = std::max(banks[b].ready_pre, cycle + cfg.tRTP);
                    grp_ready_rd[g] = std::max(grp_ready_rd[g], cycle + cfg.tCCD_L);
                    grp_ready_rd[1 - g] = std::max(grp_ready_rd[1 - g], cycle + cfg.tCCD_S);
                    chan_ready_rd_any = std::max(chan_ready_rd_any, cycle + cfg.tCCD_S);
                    chan_ready_wr_after_rd = std::max(chan_ready_wr_after_rd, cycle + cfg.tRTW);
                }
                qe.beat_idx++;
                if (qe.is_burst && qe.beat_idx < qe.beats_total) {
                    burst_owner_seq = qe.seq;
                } else {
                    if (burst_owner_seq == qe.seq) burst_owner_seq = 0;
                    queue.erase(queue.begin() + best_idx);
                }
                cmd_sent = true;
            } else if (best_kind == 2) { // ACT
                banks[b].open = true;
                banks[b].open_row = r;
                banks[b].open_idle = 0;
                banks[b].ready_col = std::max(banks[b].ready_col, cycle + cfg.tRCD);
                banks[b].ready_pre = std::max(banks[b].ready_pre, cycle + cfg.tRAS);
                grp_ready_act[g] = std::max(grp_ready_act[g], cycle + cfg.tRRD_L);
                grp_ready_act[1 - g] = std::max(grp_ready_act[1 - g], cycle + cfg.tRRD_S);
                if (act_history.size() >= 4) act_history.pop_front();
                act_history.push_back(cycle);
                record_activation(static_cast<int>(b), r, cycle);
                cmd_sent = true;
            } else if (best_kind == 3) { // PRE
                banks[b].open = false;
                banks[b].ready_act = std::max(banks[b].ready_act, cycle + cfg.tRP);
                banks[b].ready_ref = std::max(banks[b].ready_ref, cycle + cfg.tRP);
                cmd_sent = true;
            }
        }
    }

    // 8. Admit from Ports 0, 1, 2 using rotating admission pointer (eligible next cycle!)
    size_t admit_cap = (start_queue_size < 8u) ? (8u - start_queue_size) : 0u;
    int start_ptr = adm_ptr;
    for (int step = 0; step < 3 && admit_cap > 0 && queue.size() < 8u; ++step) {
        int p_idx = (start_ptr + step) % 3;
        CtrlPortOffer* offer = (p_idx < 2) ? &direct_port[p_idx] : &port2_offer;
        if (offer->valid) {
            QueueEntry qe{};
            qe.seq = next_seq++;
            qe.source = p_idx;
            qe.p_addr = offer->p_addr;
            qe.is_write = offer->is_write;
            qe.is_burst = offer->is_burst;
            qe.masks = offer->masks;
            qe.data = offer->data;
            qe.age = 0;
            qe.beat_idx = 0;
            qe.beats_total = offer->is_burst ? 4 : 1;
            queue.push_back(qe);
            offer->valid = false;
            adm_ptr = (p_idx + 1) % 3;
            admit_cap--;
        }
    }

    // 9. Channel idle -> Power-down entry (require closed + finished precharge/refresh on all banks)
    bool all_banks_idle = true;
    for (int b = 0; b < 4; ++b) {
        if (banks[b].open || cycle < banks[b].ready_act || cycle < banks[b].ready_ref) {
            all_banks_idle = false;
        }
    }
    bool truly_idle = all_banks_idle && queue.empty() && read_pipe.empty() && write_pipe.empty() && !cmd_sent && !waking && cycle >= ref_busy_until;
    if (truly_idle) {
        chan_idle_cnt++;
        if (chan_idle_cnt >= cfg.channel_idle) {
            power_down = true;
            chan_idle_cnt = 0;
        }
    } else {
        chan_idle_cnt = 0;
    }
}

void MemorySystem::tick(uint32_t cycle) {
    tick_cache(cycle);
    tick_controller(cycle);
}

} // namespace vp
