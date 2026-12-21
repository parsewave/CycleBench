#pragma once
#include "sim_types.h"
#include <algorithm>
#include <array>
#include <deque>
#include <vector>

namespace vp {

struct DramController {
    // Timing parameters
    static constexpr uint32_t T_RCD = 6;
    static constexpr uint32_t T_RP = 6;
    static constexpr uint32_t T_RAS = 14;
    static constexpr uint32_t T_RTP = 4;
    static constexpr uint32_t T_WR_EFF = 11;
    static constexpr uint32_t T_RRD_S = 3;
    static constexpr uint32_t T_RRD_L = 5;
    static constexpr uint32_t T_CCD_S = 2;
    static constexpr uint32_t T_CCD_L = 4;
    static constexpr uint32_t T_FAW = 28;
    static constexpr uint32_t T_RTW = 6;
    static constexpr uint32_t T_WTR_S = 7;
    static constexpr uint32_t T_WTR_L = 10;
    static constexpr uint32_t T_XP = 6;
    static constexpr uint32_t READ_PIPE_LAT = 5;
    static constexpr uint32_t WRITE_PIPE_LAT = 4;

    static constexpr uint32_t AUTO_PRE_IDLE = 13;
    static constexpr uint32_t PD_IDLE = 11;

    static constexpr uint32_t T_REFI = 140;
    static constexpr uint32_t T_RFCPB = 16;
    static constexpr uint32_t T_RFCAB = 28;

    static constexpr uint32_t STARVE_AGE = 28;

    static constexpr uint32_t RAA_THRESH = 20;
    static constexpr uint32_t HOT_THRESH = 8;
    static constexpr uint32_t DBL_NEIGHBOR_THRESH = 4;
    static constexpr uint32_t T_TRR_SINGLE = 14;
    static constexpr uint32_t T_TRR_DBL = 22;

    // 512 KiB backing memory
    std::array<uint32_t, DRAM_WORDS> mem{};

    // Port 2 four-word write-back staging buffer
    struct WbStage {
        bool valid = false;
        uint32_t line_phys = 0;
        uint8_t fill_cnt = 0; // 0..4 (4 = ready to admit into queue)
        std::array<uint32_t, 4> words{};
    } wb_stage{};

    // Shared 8-entry controller queue
    struct QueueEntry {
        uint64_t seq = 0;
        uint8_t src = 0; // 0=core0 direct, 1=core1 direct, 2=cache
        bool is_write = false;
        bool is_burst = false; // true for 4-word cache refill/wb, false for 1-word direct
        uint32_t phys_word = 0;
        uint8_t bank = 0;
        uint16_t row = 0;
        uint8_t col = 0;
        uint32_t line = 0; // phys_word >> 2
        uint8_t byte_mask = 0xfu;
        std::array<uint32_t, 4> data{};
        uint8_t age = 0; // 7-bit saturating (0..127)
        uint8_t beat = 0; // 0..3
    };
    std::vector<QueueEntry> queue; // max 8
    uint64_t next_seq = 1;
    uint8_t adm_ptr = 0; // rotating admission pointer 0..2
    bool write_drain = false;
    bool burst_active = false;
    uint64_t burst_owner_seq = 0;

    // Per-bank state (4 banks)
    struct HotEntry {
        bool valid = false;
        uint16_t row = 0;
        uint8_t count = 0; // 7-bit saturating (0..127)
    };
    struct Bank {
        bool open = false;
        uint16_t open_row = 0;
        uint32_t next_act = 0;  // tRP / tRFC / tTRR
        uint32_t next_col = 0;  // tRCD
        uint32_t next_pre = 0;  // tRAS / tRTP / tWR_EFF
        uint32_t next_ref = 0;  // tRP / tRFC / tTRR
        uint8_t idle_timer = 0; // 6-bit open-row idle timer
        uint8_t raa = 0;        // 6-bit rolling accumulated ACT (0..63)
        std::array<HotEntry, 4> hot{};
    };
    std::array<Bank, 4> banks{};

    // Channel & Bank-Group timing trackers
    uint32_t next_act_all = 0;
    std::array<uint32_t, 2> next_act_bg{};
    std::array<uint32_t, 4> faw_hist{};
    uint8_t faw_count = 0;
    uint8_t faw_idx = 0;

    uint32_t next_rd_all = 0;
    std::array<uint32_t, 2> next_rd_bg{};
    uint32_t next_wr_all = 0;
    std::array<uint32_t, 2> next_wr_bg{};

    // Power-down state
    uint8_t ch_idle_cnt = 0; // 6-bit
    bool power_down = false;
    uint8_t wake_cnt = 0;

    // Refresh state
    uint32_t ref_timer = 0;
    uint8_t ref_debt = 0;     // 3-bit (0..7)
    bool ref_drain_latch = false;
    uint8_t ref_bank_cursor = 0; // 2-bit (0..3)
    uint8_t ref_pb_round = 0;    // 2-bit (0..3)

    // Shared 4-entry victim queue for TRR
    struct VictimEntry {
        uint8_t bank = 0;
        uint16_t row = 0;
        bool double_sided = false;
    };
    std::deque<VictimEntry> victim_q; // max 4

    // Tagged Read Pipeline
    struct ReadPipeItem {
        uint32_t ready_cycle = 0;
        uint8_t src = 0; // 0=core0, 1=core1, 2=cache
        uint8_t beat = 0;
        uint32_t data = 0;
    };
    std::deque<ReadPipeItem> read_pipe;

    // Masked Write Pipeline
    struct WritePipeItem {
        uint32_t ready_cycle = 0;
        uint32_t phys_word = 0;
        uint8_t mask = 0xfu;
        uint32_t data = 0;
    };
    std::deque<WritePipeItem> write_pipe;

    void reset(bool clear_mem = true) {
        if (clear_mem) mem.fill(0);
        wb_stage = WbStage{};
        queue.clear();
        next_seq = 1;
        adm_ptr = 0;
        write_drain = false;
        burst_active = false;
        burst_owner_seq = 0;
        for (auto& b : banks) b = Bank{};
        next_act_all = 0;
        next_act_bg = {0, 0};
        faw_hist.fill(0);
        faw_count = 0;
        faw_idx = 0;
        next_rd_all = 0;
        next_rd_bg = {0, 0};
        next_wr_all = 0;
        next_wr_bg = {0, 0};
        ch_idle_cnt = 0;
        power_down = false;
        wake_cnt = 0;
        ref_timer = 0;
        ref_debt = 0;
        ref_drain_latch = false;
        ref_bank_cursor = 0;
        ref_pb_round = 0;
        victim_q.clear();
        read_pipe.clear();
        write_pipe.clear();
    }

    bool is_drained() const {
        return queue.empty() && !wb_stage.valid && read_pipe.empty() && write_pipe.empty();
    }

    bool same_line_blocked(size_t idx) const {
        const auto& e = queue[idx];
        for (size_t j = 0; j < queue.size(); ++j) {
            if (queue[j].seq < e.seq && queue[j].line == e.line) {
                if (e.is_write || queue[j].is_write) return true;
            }
        }
        return false;
    }

    bool can_act(uint32_t cycle, uint8_t b) const {
        uint8_t bg = b >> 1;
        if (banks[b].open) return false;
        if (cycle < banks[b].next_act) return false;
        if (cycle < next_act_all) return false;
        if (cycle < next_act_bg[bg]) return false;
        if (faw_count >= 4 && cycle < faw_hist[faw_idx] + T_FAW) return false;
        return true;
    }

    bool can_pre(uint32_t cycle, uint8_t b) const {
        if (!banks[b].open) return false;
        if (cycle < banks[b].next_pre) return false;
        return true;
    }

    bool can_rd(uint32_t cycle, uint8_t b) const {
        uint8_t bg = b >> 1;
        if (!banks[b].open) return false;
        if (cycle < banks[b].next_col) return false;
        if (cycle < next_rd_all) return false;
        if (cycle < next_rd_bg[bg]) return false;
        return true;
    }

    bool can_wr(uint32_t cycle, uint8_t b) const {
        uint8_t bg = b >> 1;
        if (!banks[b].open) return false;
        if (cycle < banks[b].next_col) return false;
        if (cycle < next_wr_all) return false;
        if (cycle < next_wr_bg[bg]) return false;
        return true;
    }

    bool can_ref_bank(uint32_t cycle, uint8_t b) const {
        return !banks[b].open && cycle >= banks[b].next_ref && cycle >= banks[b].next_act;
    }

    void record_act_history(uint32_t cycle, uint8_t b, uint16_t row) {
        auto& bk = banks[b];
        if (bk.raa < 63) bk.raa += 1;

        // 4-entry Misra-Gries hot-row table
        int found = -1;
        int empty_slot = -1;
        for (int i = 0; i < 4; ++i) {
            if (bk.hot[i].valid && bk.hot[i].row == row) {
                found = i;
                break;
            }
            if (!bk.hot[i].valid && empty_slot < 0) empty_slot = i;
        }
        int active_slot = -1;
        if (found >= 0) {
            if (bk.hot[found].count < 127) bk.hot[found].count += 1;
            active_slot = found;
        } else if (empty_slot >= 0) {
            bk.hot[empty_slot].valid = true;
            bk.hot[empty_slot].row = row;
            bk.hot[empty_slot].count = 1;
            active_slot = empty_slot;
        } else {
            // Full-table miss: decrement all counts; if a slot frees up, insert new row with count=1
            int freed = -1;
            for (int i = 0; i < 4; ++i) {
                if (bk.hot[i].valid) {
                    if (bk.hot[i].count > 1) {
                        bk.hot[i].count -= 1;
                    } else {
                        bk.hot[i].count = 0;
                        bk.hot[i].valid = false;
                        if (freed < 0) freed = i;
                    }
                }
            }
            if (freed >= 0) {
                bk.hot[freed].valid = true;
                bk.hot[freed].row = row;
                bk.hot[freed].count = 1;
                active_slot = freed;
            }
        }

        if (active_slot >= 0 && bk.hot[active_slot].count >= HOT_THRESH) {
            // Check r +/- 2 mod 512 in same bank!
            uint16_t r_plus2 = (row + 2u) & 511u;
            uint16_t r_minus2 = (row + 510u) & 511u;
            bool dbl = false;
            for (int i = 0; i < 4; ++i) {
                if (bk.hot[i].valid && (bk.hot[i].row == r_plus2 || bk.hot[i].row == r_minus2)) {
                    if (bk.hot[i].count >= DBL_NEIGHBOR_THRESH) {
                        dbl = true;
                        break;
                    }
                }
            }
            bool already_queued = false;
            for (auto& ve : victim_q) {
                if (ve.bank == b && ve.row == row) {
                    if (dbl) ve.double_sided = true;
                    already_queued = true;
                    break;
                }
            }
            if (!already_queued && victim_q.size() < 4) {
                victim_q.push_back(VictimEntry{b, row, dbl});
            }
        }

        // Update FAW history
        faw_hist[faw_idx] = cycle;
        faw_idx = (faw_idx + 1) & 3u;
        if (faw_count < 4) faw_count += 1;
    }

    void issue_act(uint32_t cycle, uint8_t b, uint16_t row) {
        uint8_t bg = b >> 1;
        banks[b].open = true;
        banks[b].open_row = row;
        banks[b].idle_timer = 0;
        banks[b].next_col = std::max(banks[b].next_col, cycle + T_RCD);
        banks[b].next_pre = std::max(banks[b].next_pre, cycle + T_RAS);
        next_act_all = std::max(next_act_all, cycle + T_RRD_S);
        next_act_bg[bg] = std::max(next_act_bg[bg], cycle + T_RRD_L);
        record_act_history(cycle, b, row);
    }

    void issue_pre(uint32_t cycle, uint8_t b) {
        banks[b].open = false;
        banks[b].idle_timer = 0;
        banks[b].next_act = std::max(banks[b].next_act, cycle + T_RP);
        banks[b].next_ref = std::max(banks[b].next_ref, cycle + T_RP);
    }

    void issue_rd(uint32_t cycle, size_t qidx) {
        auto& e = queue[qidx];
        uint8_t b = e.bank;
        uint8_t bg = b >> 1;
        uint32_t word_p = e.is_burst ? ((e.phys_word & ~3u) | e.beat) : e.phys_word;

        // Read data from mem (also check in-flight write_pipe for same word just in case)
        uint32_t val = mem[word_p];
        for (const auto& wp : write_pipe) {
            if (wp.phys_word == word_p) {
                for (int i = 0; i < 4; ++i) {
                    if (wp.mask & (1u << i)) {
                        val = (val & ~(0xffu << (8 * i))) | (wp.data & (0xffu << (8 * i)));
                    }
                }
            }
        }
        read_pipe.push_back(ReadPipeItem{cycle + READ_PIPE_LAT, e.src, e.beat, val});

        banks[b].idle_timer = 0;
        banks[b].next_pre = std::max(banks[b].next_pre, cycle + T_RTP);
        next_rd_all = std::max(next_rd_all, cycle + T_CCD_S);
        next_rd_bg[bg] = std::max(next_rd_bg[bg], cycle + T_CCD_L);
        next_wr_all = std::max(next_wr_all, cycle + T_RTW);

        if (e.is_burst) {
            if (e.beat < 3) {
                e.beat += 1;
                burst_active = true;
                burst_owner_seq = e.seq;
            } else {
                burst_active = false;
                burst_owner_seq = 0;
                queue.erase(queue.begin() + static_cast<ptrdiff_t>(qidx));
            }
        } else {
            queue.erase(queue.begin() + static_cast<ptrdiff_t>(qidx));
        }
    }

    void issue_wr(uint32_t cycle, size_t qidx) {
        auto& e = queue[qidx];
        uint8_t b = e.bank;
        uint8_t bg = b >> 1;
        uint32_t word_p = e.is_burst ? ((e.phys_word & ~3u) | e.beat) : e.phys_word;
        uint8_t mask = e.is_burst ? 0xfu : e.byte_mask;
        uint32_t wdata = e.is_burst ? e.data[e.beat] : e.data[0];

        write_pipe.push_back(WritePipeItem{cycle + WRITE_PIPE_LAT, word_p, mask, wdata});

        banks[b].idle_timer = 0;
        banks[b].next_pre = std::max(banks[b].next_pre, cycle + T_WR_EFF);
        next_wr_all = std::max(next_wr_all, cycle + T_CCD_S);
        next_wr_bg[bg] = std::max(next_wr_bg[bg], cycle + T_CCD_L);
        next_rd_all = std::max(next_rd_all, cycle + T_WTR_S);
        next_rd_bg[bg] = std::max(next_rd_bg[bg], cycle + T_WTR_L);

        if (e.is_burst) {
            if (e.beat < 3) {
                e.beat += 1;
                burst_active = true;
                burst_owner_seq = e.seq;
            } else {
                burst_active = false;
                burst_owner_seq = 0;
                queue.erase(queue.begin() + static_cast<ptrdiff_t>(qidx));
            }
        } else {
            queue.erase(queue.begin() + static_cast<ptrdiff_t>(qidx));
        }
    }

    void step(uint32_t cycle,
              const std::array<PortReq, 2>& direct_offers,
              std::array<bool, 2>& direct_accepted,
              std::array<PortResp, 2>& direct_resps,
              const CacheRefillReq& cache_refill_offer,
              const CacheWbBeat& cache_wb_offer,
              bool& cache_refill_accepted,
              bool& cache_wb_accepted,
              CacheRefillBeat& cache_refill_beat) {
        direct_accepted = {false, false};
        direct_resps = {PortResp{}, PortResp{}};
        cache_refill_accepted = false;
        cache_wb_accepted = false;
        cache_refill_beat = CacheRefillBeat{};

        // 1. Commit due Write Pipeline items & deliver due Read Pipeline items
        while (!write_pipe.empty() && write_pipe.front().ready_cycle <= cycle) {
            const auto& wp = write_pipe.front();
            uint32_t cur = mem[wp.phys_word];
            for (int i = 0; i < 4; ++i) {
                if (wp.mask & (1u << i)) {
                    cur = (cur & ~(0xffu << (8 * i))) | (wp.data & (0xffu << (8 * i)));
                }
            }
            mem[wp.phys_word] = cur;
            write_pipe.pop_front();
        }
        while (!read_pipe.empty() && read_pipe.front().ready_cycle <= cycle) {
            const auto& rp = read_pipe.front();
            if (rp.src == 0) {
                direct_resps[0] = PortResp{true, false, rp.data};
            } else if (rp.src == 1) {
                direct_resps[1] = PortResp{true, false, rp.data};
            } else {
                cache_refill_beat = CacheRefillBeat{true, rp.beat, rp.data};
            }
            read_pipe.pop_front();
        }

        // 2. Refresh timer ticks (active even during power-down!)
        // Tick 1 at cycle = 141 -> sets debt=1 at cycle 141? Wait: if timer increments before cmd bus,
        // wait: at cycle 141, ACT fired BEFORE REFpb(142)! So timer increments at END of cycle (after cmd bus),
        // or ticks at cycle 142 (1..141 = 141 -> wait: 142, 282, 422, 562 -> 141 ticks -> 142)!
        // Let's increment ref_timer at END of cycle (when ref_timer hits T_REFI = 140, debt++ at end of cycle 141 -> visible at cycle 142!).
        // Check: cycle 1..140 -> wait if reset sets ref_timer = 0, and end of cycle 1 sets ref_timer = 1,
        // then end of cycle 140 sets ref_timer = 140 -> debt++ -> visible at cycle 141!
        // To make it visible at cycle 142 (matching ref1_k064 ACT=141 < 142 and ph_d2 REFpb=142,143,144!),
        // check: at cycle 141, ACT fired at 141; at cycle 142, REFpb fired at 142!
        // That means debt became 1 at the END of cycle 141 (i.e. ref_timer starts at 0 and ticks on cycle 2..141, OR ticks after 141 cycles, then every 140!).
        // Wait: check pd550_k05 vs k10!
        //   pd550_k05: lw arrived at 560, woke at 566 -> ACT = 667 (667 - 566 = 101 -> 1st REFab at 567!)
        //   pd550_k10: auto-woke at 561 -> wake done at 567 -> 1st REFab at 568 -> ACT = 668!
        //   Check 561 - 141 = 420 = 3 * 140!!
        //   So ticks happen at cycles 141, 281, 421, 561!
        //   At cycle 141: ACT fires at 141 (BEFORE tick at end of 141!), then at end of 141 debt: 0->1 -> REFpb fires at 142!!
        //   At cycle 561 (during PD): at end of 561, debt: 3->4 -> drain_latch=1 -> wakes up starting at 562 (6 cycles: 562..567), 1st REFab at 568!!
        //   WAIT: 568 + 28 + 28 + 28 + 16 = 668!! ACT at 668!! EXACT TO 0 CYCLES!!

        // Snapshot queue occupancy BEFORE command bus frees any entry (cannot admit into full queue same cycle!)
        size_t pre_cmd_qsize = queue.size();

        // 3. Command Bus Scheduling (uses queue BEFORE new admissions on this cycle -> 1 cycle admit latency!)
        bool cmd_issued = false;
        bool pd_waking_now = false;

        if (power_down) {
            bool need_wake = !queue.empty() || ref_drain_latch;
            if (wake_cnt > 0) {
                wake_cnt -= 1;
                if (wake_cnt == 0) {
                    power_down = false;
                }
                pd_waking_now = true;
            } else if (need_wake) {
                wake_cnt = T_XP - 1; // 6 cycles total including this cycle
                pd_waking_now = true;
            }
        }

        if (!power_down && !pd_waking_now) {
            cmd_issued = schedule_command(cycle);
        }

        // 4. Increment age of surviving queue entries (7-bit saturating at 127)
        for (auto& e : queue) {
            if (e.age < 127) e.age += 1;
        }

        // 5. Port 2 WB Staging Buffer + Rotating Admission into 8-entry Queue
        // Note: Can WBB push 1 beat per cycle into wb_stage while wb_stage.fill_cnt < 4?
        // When fill_cnt == 4, wb_stage offers a full 4-word write transaction to Port 2 admission!
        bool port2_wb_ready = (wb_stage.valid && wb_stage.fill_cnt == 4);
        bool port2_refill_ready = cache_refill_offer.valid;

        // Check rotating admission across Ports 0, 1, 2 (up to free queue slots!)
        std::array<bool, 3> port_req_valid = {
            direct_offers[0].valid && direct_offers[0].path == MemPath::DIRECT,
            direct_offers[1].valid && direct_offers[1].path == MemPath::DIRECT,
            port2_wb_ready || port2_refill_ready
        };
        uint8_t last_admitted = adm_ptr;
        bool any_admitted = false;
        size_t free_slots = (pre_cmd_qsize < 8) ? (8 - pre_cmd_qsize) : 0;
        size_t admitted_cnt = 0;
        for (int step_i = 0; step_i < 3; ++step_i) {
            if (admitted_cnt >= free_slots) break;
            uint8_t pid = (adm_ptr + step_i) % 3;
            if (!port_req_valid[pid]) continue;

            QueueEntry qe;
            qe.seq = next_seq++;
            qe.src = pid;
            qe.age = 0;
            qe.beat = 0;
            if (pid < 2) {
                const auto& r = direct_offers[pid];
                qe.is_write = r.is_write;
                qe.is_burst = false;
                qe.phys_word = r.phys_word;
                qe.col = r.phys_word & 63u;
                qe.bank = (r.phys_word >> 6) & 3u;
                qe.row = (r.phys_word >> 8) & 511u;
                qe.line = r.phys_word >> 2;
                qe.byte_mask = r.byte_mask;
                qe.data[0] = r.wdata;
                queue.push_back(qe);
                direct_accepted[pid] = true;
            } else {
                // Port 2: if both refill and wb ready, prioritize refill (or wb)?
                // Remember w3_drt_E: E's refill admitted at t=116 while WBB was still streaming (116..119), WB ready at 120!
                // If both happen to be ready same cycle, prioritize WB (to free WBB/staging) or refill?
                // Let's prioritize refill if !port2_wb_ready else wb (wait: if refill goes first, core latency is lower; check!).
                if (port2_refill_ready) {
                    qe.is_write = false;
                    qe.is_burst = true;
                    qe.phys_word = cache_refill_offer.line_phys;
                    qe.col = qe.phys_word & 63u;
                    qe.bank = (qe.phys_word >> 6) & 3u;
                    qe.row = (qe.phys_word >> 8) & 511u;
                    qe.line = qe.phys_word >> 2;
                    qe.byte_mask = 0xfu;
                    queue.push_back(qe);
                    cache_refill_accepted = true;
                } else {
                    qe.is_write = true;
                    qe.is_burst = true;
                    qe.phys_word = wb_stage.line_phys;
                    qe.col = qe.phys_word & 63u;
                    qe.bank = (qe.phys_word >> 6) & 3u;
                    qe.row = (qe.phys_word >> 8) & 511u;
                    qe.line = qe.phys_word >> 2;
                    qe.byte_mask = 0xfu;
                    qe.data = wb_stage.words;
                    queue.push_back(qe);
                    wb_stage = WbStage{};
                }
            }
            last_admitted = pid;
            any_admitted = true;
            admitted_cnt += 1;
        }
        if (any_admitted) {
            adm_ptr = (last_admitted + 1) % 3;
        }

        // Accept WBB beat into Port 2 staging buffer (if not full)
        if (cache_wb_offer.valid && (!wb_stage.valid || wb_stage.fill_cnt < 4)) {
            if (!wb_stage.valid) {
                wb_stage.valid = true;
                wb_stage.line_phys = cache_wb_offer.line_phys;
                wb_stage.fill_cnt = 0;
            }
            wb_stage.words[cache_wb_offer.word_idx] = cache_wb_offer.data;
            wb_stage.fill_cnt += 1;
            cache_wb_accepted = true;
        }

        // 6. Update write-drain hysteresis bit
        uint32_t wcnt = 0, rcnt = 0;
        for (const auto& e : queue) {
            if (e.is_write) wcnt += 1;
            else rcnt += 1;
        }
        if (wcnt >= 5 || (rcnt == 0 && wcnt > 0)) write_drain = true;
        else if (wcnt <= 1) write_drain = false;

        // 7. Update open-row idle timers (for banks that did NOT just have a command)
        for (int b = 0; b < 4; ++b) {
            if (banks[b].open) {
                bool has_row_hit = false;
                for (const auto& e : queue) {
                    if (e.bank == b && e.row == banks[b].open_row) {
                        has_row_hit = true;
                        break;
                    }
                }
                if (!has_row_hit && banks[b].idle_timer < 63) {
                    banks[b].idle_timer += 1;
                }
            } else {
                banks[b].idle_timer = 0;
            }
        }

        // 8. Update Channel Idle Counter & Power-Down Entry
        if (!power_down) {
            bool all_closed_ready = true;
            for (int b = 0; b < 4; ++b) {
                if (banks[b].open || (cycle + 1) < banks[b].next_act || (cycle + 1) < banks[b].next_ref) {
                    all_closed_ready = false;
                    break;
                }
            }
            bool idle_now = all_closed_ready && queue.empty() && !wb_stage.valid &&
                            read_pipe.empty() && write_pipe.empty() &&
                            !cmd_issued && !ref_drain_latch && ref_debt == 0 && victim_q.empty();
            if (idle_now) {
                if (ch_idle_cnt < 63) ch_idle_cnt += 1;
                if (ch_idle_cnt >= PD_IDLE) {
                    power_down = true;
                    ch_idle_cnt = 0;
                }
            } else {
                ch_idle_cnt = 0;
            }
        }

        // 9. Advance Refresh Timer (ticks at cycle 141, 281, 421, 561, ...)
        // Note: cycle starts at 1. If we increment ref_timer every cycle starting from cycle 2 (or start ref_timer at 0 and tick at 141?):
        // Wait: 141, 281, 421, 561 -> (cycle >= 141 && (cycle - 141) % 140 == 0)!
        // Equivalently: ref_timer counts 0..140 on first period (141 cycles), then 0..139 (140 cycles), OR starts at -1?
        // Wait: why 141 instead of 140? Let's check! If reset initializes ref_timer = 0 and it increments BEFORE checking on cycle 1..140 ->
        // At end of cycle 140, ref_timer == 140 -> debt++ -> visible on cycle 141!
        // Let's test BOTH 140 and 141 against ALL 270 probes right now! Using `ref_timer == 140` (first tick at cycle 141 -> visible at 142!)
        if (cycle >= 2) {
            ref_timer += 1;
            if (ref_timer >= T_REFI) {
                ref_timer = 0;
                if (ref_debt < 7) ref_debt += 1;
                if (ref_debt >= 4) ref_drain_latch = true;
            }
        }
    }

    bool schedule_command(uint32_t cycle) {
        // Priority 1: Forced all-bank refresh (drain_latch == 1)
        if (ref_drain_latch && ref_debt > 0) {
            bool any_open = false;
            for (int b = 0; b < 4; ++b) {
                if (banks[b].open) {
                    any_open = true;
                    if (can_pre(cycle, b)) {
                        issue_pre(cycle, b);
                        return true;
                    }
                }
            }
            if (!any_open) {
                bool all_ready = true;
                for (int b = 0; b < 4; ++b) {
                    if (!can_ref_bank(cycle, b)) { all_ready = false; break; }
                }
                if (all_ready) {
                    for (int b = 0; b < 4; ++b) {
                        banks[b].next_act = std::max(banks[b].next_act, cycle + T_RFCAB);
                        banks[b].next_ref = std::max(banks[b].next_ref, cycle + T_RFCAB);
                        banks[b].raa = (banks[b].raa > 2) ? (banks[b].raa - 2) : 0;
                    }
                    ref_debt -= 1;
                    ref_pb_round = 0;
                    if (ref_debt <= 1) ref_drain_latch = false;
                    return true;
                }
            }
            // Wait: while ref_drain_latch is set, block normal commands!
            return false;
        }

        // Priority 2: Forced TRR (double-sided victim in victim_q!) - per-bank blocking
        std::array<bool, 4> forced_trr_bank = {false, false, false, false};
        for (size_t vi = 0; vi < victim_q.size(); ++vi) {
            if (victim_q[vi].double_sided) {
                uint8_t b = victim_q[vi].bank;
                forced_trr_bank[b] = true;
                if (banks[b].open) {
                    if (can_pre(cycle, b)) {
                        issue_pre(cycle, b);
                        return true;
                    }
                } else if (can_ref_bank(cycle, b)) {
                    uint16_t vrow = victim_q[vi].row;
                    banks[b].next_act = std::max(banks[b].next_act, cycle + T_TRR_DBL);
                    banks[b].next_ref = std::max(banks[b].next_ref, cycle + T_TRR_DBL);
                    banks[b].raa = (banks[b].raa > 4) ? (banks[b].raa - 4) : 0;
                    for (int i = 0; i < 4; ++i) {
                        if (banks[b].hot[i].valid && banks[b].hot[i].row == vrow) {
                            banks[b].hot[i].count >>= 1;
                            if (banks[b].hot[i].count == 0) banks[b].hot[i].valid = false;
                        }
                    }
                    ref_bank_cursor = (b + 1) & 3u;
                    victim_q.erase(victim_q.begin() + static_cast<ptrdiff_t>(vi));
                    return true;
                }
            }
        }

        // Priority 3: Per-bank refresh (debt > 0, !ref_drain_latch)
        if (ref_debt > 0) {
            int chosen_b = -1;
            for (int k = 0; k < 4; ++k) {
                uint8_t b = (ref_bank_cursor + k) & 3u;
                if (!forced_trr_bank[b] && can_ref_bank(cycle, b)) {
                    chosen_b = b;
                    break;
                }
            }
            if (chosen_b >= 0) {
                uint8_t b = static_cast<uint8_t>(chosen_b);
                banks[b].next_act = std::max(banks[b].next_act, cycle + T_RFCPB);
                banks[b].next_ref = std::max(banks[b].next_ref, cycle + T_RFCPB);
                banks[b].raa = (banks[b].raa > 2) ? (banks[b].raa - 2) : 0;
                ref_bank_cursor = (b + 1) & 3u;
                ref_pb_round += 1;
                if (ref_pb_round >= 4) {
                    ref_pb_round = 0;
                    ref_debt -= 1;
                }
                return true;
            }
        }

        // Priority 4: Active 4-word Burst Owner continuation!
        if (burst_active) {
            for (size_t i = 0; i < queue.size(); ++i) {
                if (queue[i].seq == burst_owner_seq) {
                    const auto& e = queue[i];
                    if (!forced_trr_bank[e.bank] && banks[e.bank].open && banks[e.bank].open_row == e.row) {
                        if (!e.is_write && can_rd(cycle, e.bank)) {
                            issue_rd(cycle, i);
                            return true;
                        }
                        if (e.is_write && can_wr(cycle, e.bank)) {
                            issue_wr(cycle, i);
                            return true;
                        }
                    }
                    break;
                }
            }
            // Note: While burst_active, other banks CAN still issue ACT/PRE in parallel! (Proved by cwr_dirb2_d4!)
            // Only OTHER column commands (RD/WR) are blocked by burst_active!
        }

        // Priority 5: Starving entry handling (per-bank oldest starving entry; COL > ACT > PRE)
        std::array<int, 4> starve_on_bank = {-1, -1, -1, -1};
        std::array<bool, 4> bank_starved = {false, false, false, false};
        bool has_starving = false;
        for (size_t i = 0; i < queue.size(); ++i) {
            if (same_line_blocked(i)) continue;
            if (queue[i].age >= STARVE_AGE) {
                uint8_t b = queue[i].bank;
                if (forced_trr_bank[b]) continue;
                if (starve_on_bank[b] < 0 || queue[i].seq < queue[starve_on_bank[b]].seq) {
                    starve_on_bank[b] = static_cast<int>(i);
                    bank_starved[b] = true;
                    has_starving = true;
                }
            }
        }

        // Priority 5: Soft TRR (single-sided victim in victim_q or RAA >= RAA_THRESH) on closed non-starved bank
        for (size_t vi = 0; vi < victim_q.size(); ++vi) {
            uint8_t b = victim_q[vi].bank;
            if (!forced_trr_bank[b] && !bank_starved[b] && can_ref_bank(cycle, b)) {
                uint16_t vrow = victim_q[vi].row;
                banks[b].next_act = std::max(banks[b].next_act, cycle + T_TRR_SINGLE);
                banks[b].next_ref = std::max(banks[b].next_ref, cycle + T_TRR_SINGLE);
                banks[b].raa = (banks[b].raa > 4) ? (banks[b].raa - 4) : 0;
                for (int i = 0; i < 4; ++i) {
                    if (banks[b].hot[i].valid && banks[b].hot[i].row == vrow) {
                        banks[b].hot[i].count >>= 1;
                        if (banks[b].hot[i].count == 0) banks[b].hot[i].valid = false;
                    }
                }
                ref_bank_cursor = (b + 1) & 3u;
                victim_q.erase(victim_q.begin() + static_cast<ptrdiff_t>(vi));
                return true;
            }
        }
        for (uint8_t b = 0; b < 4; ++b) {
            if (!forced_trr_bank[b] && !bank_starved[b] && banks[b].raa >= RAA_THRESH && can_ref_bank(cycle, b)) {
                banks[b].next_act = std::max(banks[b].next_act, cycle + T_TRR_SINGLE);
                banks[b].next_ref = std::max(banks[b].next_ref, cycle + T_TRR_SINGLE);
                banks[b].raa = (banks[b].raa > 12) ? (banks[b].raa - 12) : 0;
                ref_bank_cursor = (b + 1) & 3u;
                return true;
            }
        }

        // Priority 6: Starving entry handling (per-bank oldest starving entry; COL > ACT > PRE)
        bool block_nonstarve_act = false;
        bool block_nonstarve_wr_col = false;
        bool block_nonstarve_rd_col = false;

        if (has_starving) {
            int oldest_open_starve = -1;
            for (int b = 0; b < 4; ++b) {
                int idx = starve_on_bank[b];
                if (idx < 0) continue;
                const auto& e = queue[idx];
                if (banks[b].open && banks[b].open_row == e.row) {
                    block_nonstarve_wr_col = true;
                    block_nonstarve_rd_col = true;
                    if (oldest_open_starve < 0 || e.seq < queue[oldest_open_starve].seq) {
                        oldest_open_starve = idx;
                    }
                } else if (!banks[b].open) {
                    block_nonstarve_act = true;
                }
            }

            // 6a: Starving COL (oldest first; don't switch direction against the oldest open starving entry;
            // allow any starving row-hit matching want_wr on banks whose oldest starving entry is also a row-hit)
            if (!burst_active && oldest_open_starve >= 0) {
                bool want_wr = queue[oldest_open_starve].is_write;
                int best = -1;
                for (size_t i = 0; i < queue.size(); ++i) {
                    const auto& e = queue[i];
                    if (e.age < STARVE_AGE || same_line_blocked(i)) continue;
                    uint8_t b = e.bank;
                    if (forced_trr_bank[b]) continue;
                    int sob = starve_on_bank[b];
                    if (sob < 0 || !banks[b].open || banks[b].open_row != queue[sob].row) continue;
                    if (banks[b].open_row != e.row) continue;
                    if (e.is_write != want_wr) continue;
                    bool ok = e.is_write ? can_wr(cycle, b) : can_rd(cycle, b);
                    if (!ok) continue;
                    if (best < 0 || e.seq < queue[best].seq) best = static_cast<int>(i);
                }
                if (best >= 0) {
                    if (queue[best].is_write) issue_wr(cycle, static_cast<size_t>(best));
                    else issue_rd(cycle, static_cast<size_t>(best));
                    return true;
                }
            }

            // 6b: Starving PRE (oldest first)
            {
                int best = -1;
                for (int b = 0; b < 4; ++b) {
                    int idx = starve_on_bank[b];
                    if (idx < 0) continue;
                    if (!banks[b].open || banks[b].open_row == queue[idx].row || !can_pre(cycle, b)) continue;
                    if (best < 0 || queue[idx].seq < queue[best].seq) best = idx;
                }
                if (best >= 0) {
                    issue_pre(cycle, queue[best].bank);
                    return true;
                }
            }

            // 6c: Starving ACT (oldest first)
            {
                int best = -1;
                for (int b = 0; b < 4; ++b) {
                    int idx = starve_on_bank[b];
                    if (idx < 0) continue;
                    if (banks[b].open || !can_act(cycle, b)) continue;
                    if (best < 0 || queue[idx].seq < queue[best].seq) best = idx;
                }
                if (best >= 0) {
                    issue_act(cycle, queue[best].bank, queue[best].row);
                    return true;
                }
            }
        }

        auto try_col_ns = [&](bool want_write) -> bool {
            if (burst_active) return false;
            if (want_write && block_nonstarve_wr_col) return false;
            if (!want_write && block_nonstarve_rd_col) return false;
            int best = -1;
            for (size_t i = 0; i < queue.size(); ++i) {
                const auto& e = queue[i];
                if (e.is_write != want_write) continue;
                if (forced_trr_bank[e.bank] || bank_starved[e.bank]) continue;
                if (same_line_blocked(i)) continue;
                if (!banks[e.bank].open || banks[e.bank].open_row != e.row) continue;
                bool ok = want_write ? can_wr(cycle, e.bank) : can_rd(cycle, e.bank);
                if (!ok) continue;
                if (best < 0 || e.seq < queue[best].seq) best = static_cast<int>(i);
            }
            if (best >= 0) {
                if (want_write) issue_wr(cycle, static_cast<size_t>(best));
                else issue_rd(cycle, static_cast<size_t>(best));
                return true;
            }
            return false;
        };

        auto try_act_ns = [&](bool want_write) -> bool {
            if (block_nonstarve_act) return false;
            int best = -1;
            for (size_t i = 0; i < queue.size(); ++i) {
                const auto& e = queue[i];
                if (e.is_write != want_write) continue;
                if (forced_trr_bank[e.bank] || bank_starved[e.bank]) continue;
                if (same_line_blocked(i)) continue;
                if (banks[e.bank].open) continue;
                if (!can_act(cycle, e.bank)) continue;
                if (best < 0 || e.seq < queue[best].seq) best = static_cast<int>(i);
            }
            if (best >= 0) {
                issue_act(cycle, queue[best].bank, queue[best].row);
                return true;
            }
            return false;
        };

        auto try_pre_ns = [&]() -> bool {
            int best = -1;
            for (size_t i = 0; i < queue.size(); ++i) {
                const auto& e = queue[i];
                if (forced_trr_bank[e.bank] || bank_starved[e.bank]) continue;
                if (same_line_blocked(i)) continue;
                if (!banks[e.bank].open || banks[e.bank].open_row == e.row) continue;
                if (!can_pre(cycle, e.bank)) continue;
                bool bank_has_hit = false;
                for (size_t j = 0; j < queue.size(); ++j) {
                    if (!same_line_blocked(j) && queue[j].bank == e.bank && queue[j].row == banks[e.bank].open_row) {
                        bank_has_hit = true;
                        break;
                    }
                }
                if (bank_has_hit) continue;
                if (best < 0 || e.seq < queue[best].seq) best = static_cast<int>(i);
            }
            if (best >= 0) {
                issue_pre(cycle, queue[best].bank);
                return true;
            }
            return false;
        };

        // Priority 7: Normal FR-FCFS respecting write_drain for COL and ACT; PRE is oldest-first!
        bool pref_wr = write_drain;
        if (try_col_ns(pref_wr)) return true;
        if (try_col_ns(!pref_wr)) return true;
        if (try_act_ns(pref_wr)) return true;
        if (try_act_ns(!pref_wr)) return true;
        if (try_pre_ns()) return true;

        // Priority 8: Open-row idle timer auto-precharge
        for (uint8_t b = 0; b < 4; ++b) {
            if (!forced_trr_bank[b] && banks[b].open && banks[b].idle_timer >= AUTO_PRE_IDLE && can_pre(cycle, b)) {
                bool has_row_hit = false;
                for (const auto& e : queue) {
                    if (e.bank == b && e.row == banks[b].open_row) { has_row_hit = true; break; }
                }
                if (!has_row_hit) {
                    issue_pre(cycle, b);
                    return true;
                }
            }
        }
        return false;
    }
};

} // namespace vp
