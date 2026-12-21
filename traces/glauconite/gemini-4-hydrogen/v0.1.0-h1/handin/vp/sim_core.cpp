#include "sim_core.h"

namespace vp {

static inline uint32_t msb32(uint32_t v) {
    for (int i = 31; i >= 0; --i) {
        if (v & (1u << i)) return static_cast<uint32_t>(i);
    }
    return 0;
}

static inline uint8_t compute_div_dur(uint32_t a, uint32_t b) {
    if (b == 0 || a < b) return 3;
    uint32_t iters = (msb32(a) - msb32(b)) / 2 + 1;
    return static_cast<uint8_t>(3 + iters);
}

void BranchPredictor::reset() {
    ghr = 0;
    bimodal.fill(1);
    gshare.fill(1);
    chooser.fill(2);
    for (auto& e : btb) e = BtbEntry{};
    ras.fill(0);
    ras_top = 0;
    ras_depth = 0;
}

void StridePrefetcher::reset() {
    for (auto& e : table) e = PrefStreamEntry{};
    pref_miss = PrefMissRec{};
    has_second = false;
    second_line = 0;
    for (auto& s : window) s = AccuracySlot{};
    win_issued = 0;
    win_ptr = 0;
    cooldown = 0;
    degree2 = false;
}

void StridePrefetcher::update_accuracy_regime() {
    if (win_issued < 16) {
        degree2 = false;
        return;
    }
    uint32_t used_cnt = 0;
    for (const auto& s : window) {
        if (s.valid && s.used) ++used_cnt;
    }
    degree2 = (used_cnt >= 12);
}

void StridePrefetcher::record_issued(uint16_t /*line*/) {
    window[win_ptr] = AccuracySlot{true, false};
    win_ptr = static_cast<uint8_t>((win_ptr + 1) & 15u);
    if (win_issued < 16) ++win_issued;
    update_accuracy_regime();
}

void StridePrefetcher::record_used() {
    // Credit most recent unused valid slot (FIFO/window tracking)
    for (int i = 0; i < 16; ++i) {
        int idx = (static_cast<int>(win_ptr) - 1 - i + 16) & 15;
        if (window[idx].valid && !window[idx].used) {
            window[idx].used = true;
            break;
        }
    }
    update_accuracy_regime();
}

void StridePrefetcher::record_unused_evict() {
    if (win_issued >= 16) {
        uint32_t used_cnt = 0;
        for (const auto& s : window) {
            if (s.valid && s.used) ++used_cnt;
        }
        if (used_cnt <= 2) {
            cooldown = 16;
        }
    }
}

void Core::reset(uint8_t cid, uint32_t target, const std::array<uint32_t, kMaxWordsPerCore>* insn_ptr) {
    id = cid;
    text = insn_ptr;
    regs.fill(0);
    regs[15] = cid;
    fetch_pc = 0;
    finished = false;
    faulted = false;
    retired = 0;
    target_ops = target;
    last_ckpt_tick = 0;
    frozen_total = 0;

    F_slot = PipeSlot{};
    D_slot = PipeSlot{};
    X1_slot = PipeSlot{};
    X2_slot = PipeSlot{};
    M_slot = PipeSlot{};
    W_slot = PipeSlot{};

    bp.reset();
    lsu_skid.clear();
    m_in_skid = false;
    m_completed = false;
    m_result = 0;
    m_base_cycles = 0;

    sb.clear();
    sb_draining = false;
    sb_drain_timer = 0;

    for (auto& set : l1d) {
        for (auto& way : set) way = L1Way{};
    }
    miss = DemandMissRec{};
    victim = DirtyVictimLatch{};
    pending_snoop = PendingSnoopReply{};
    pref.reset();

    res_valid = false;
    res_line = 0;
    fail_ctr = 0;
    backoff_timer = 0;
    lrw_reg_pending = false;

    for (auto& q : tx_q) q.clear();
    for (auto& q : rx_fifo) q.clear();
    rx_credits.fill(2);
}

uint32_t Core::read_reg(uint32_t r) const {
    if (r == 0) return 0;
    if (r == 15) return id;
    return regs[r & 0xFu];
}

int Core::find_l1_way(uint16_t line) const {
    uint32_t set = line & 0xFu;
    uint8_t tag = static_cast<uint8_t>((line >> 4) & 0xFFu);
    for (int w = 0; w < 4; ++w) {
        if (l1d[set][w].state != CohState::I && l1d[set][w].tag == tag) {
            return w;
        }
    }
    return -1;
}

int Core::pick_l1_victim(uint32_t set) const {
    for (int w = 0; w < 4; ++w) {
        if (l1d[set][w].state == CohState::I) return w;
    }
    for (int round = 0; round < 4; ++round) {
        for (int w = 0; w < 4; ++w) {
            if (l1d[set][w].rrpv == 3) return w;
        }
        // scan helper without mutating const here
        uint8_t min_dist = 3;
        for (int w = 0; w < 4; ++w) {
            min_dist = std::min(min_dist, static_cast<uint8_t>(3 - l1d[set][w].rrpv));
        }
        (void)min_dist;
        break;
    }
    // Mutating scan is done in install_l1_line
    return 0;
}

bool Core::l1_can_evict_way(uint32_t set, int way) const {
    if (l1d[set][way].state == CohState::M && victim.valid) {
        return false; // 1-entry dirty victim latch full
    }
    return true;
}

void Core::promote_l1(uint32_t set, int way) {
    l1d[set][way].rrpv = 0;
    if (l1d[set][way].prefetched && !l1d[set][way].pref_used) {
        l1d[set][way].pref_used = true;
        pref.record_used();
    }
}

bool Core::prepare_l1_miss_victim(uint16_t line) {
    if (find_l1_way(line) >= 0) return true;
    uint32_t set = line & 0xFu;
    for (int w = 0; w < 4; ++w) {
        if (l1d[set][w].state == CohState::I) return true;
    }
    int victim_w = -1;
    while (true) {
        for (int w = 0; w < 4; ++w) {
            if (l1d[set][w].rrpv == 3) {
                victim_w = w;
                break;
            }
        }
        if (victim_w >= 0) break;
        for (int w = 0; w < 4; ++w) {
            if (l1d[set][w].rrpv < 3) ++l1d[set][w].rrpv;
        }
    }
    auto& vw = l1d[set][victim_w];
    if (vw.state == CohState::M && victim.valid) {
        return false;
    }
    uint16_t vline = static_cast<uint16_t>((static_cast<uint16_t>(vw.tag) << 4) | set);
    if (vw.prefetched && !vw.pref_used) {
        pref.record_unused_evict();
    }
    if (res_valid && res_line == vline) {
        res_valid = false;
    }
    if (vw.state == CohState::M) {
        victim.valid = true;
        victim.line = vline;
        victim.data = vw.data;
        victim.wb_sent = false;
    }
    vw.state = CohState::I;
    return true;
}

void Core::install_l1_line(uint16_t line, CohState st, const std::array<uint8_t, 16>& data, bool is_pref, uint8_t init_rrpv) {
    int exist = find_l1_way(line);
    uint32_t set = line & 0xFu;
    uint8_t tag = static_cast<uint8_t>((line >> 4) & 0xFFu);
    if (exist >= 0) {
        l1d[set][exist].state = st;
        l1d[set][exist].data = data;
        return;
    }
    int victim_w = -1;
    for (int w = 0; w < 4; ++w) {
        if (l1d[set][w].state == CohState::I) {
            victim_w = w;
            break;
        }
    }
    if (victim_w < 0) {
        while (true) {
            for (int w = 0; w < 4; ++w) {
                if (l1d[set][w].rrpv == 3) {
                    victim_w = w;
                    break;
                }
            }
            if (victim_w >= 0) break;
            for (int w = 0; w < 4; ++w) {
                if (l1d[set][w].rrpv < 3) ++l1d[set][w].rrpv;
            }
        }
        auto& vw = l1d[set][victim_w];
        uint16_t vline = static_cast<uint16_t>((static_cast<uint16_t>(vw.tag) << 4) | set);
        if (vw.prefetched && !vw.pref_used) {
            pref.record_unused_evict();
        }
        if (res_valid && res_line == vline) {
            res_valid = false; // local eviction breaks reservation
        }
        if (vw.state == CohState::M) {
            // Move to dirty victim latch; caller ensures latch free before calling install
            victim.valid = true;
            victim.line = vline;
            victim.data = vw.data;
            victim.wb_sent = false;
        }
        vw.state = CohState::I;
    }
    auto& nw = l1d[set][victim_w];
    nw.state = st;
    nw.tag = tag;
    nw.rrpv = init_rrpv;
    nw.prefetched = is_pref;
    nw.pref_used = false;
    nw.data = data;
}

void Core::step_wb(uint32_t tick, std::vector<CkptRecord>& ckpts) {
    if (finished || !W_slot.valid) return;
    if (!W_slot.insn.valid) {
        faulted = true;
        finished = true;
        return;
    }
    if (W_slot.writes_rd && W_slot.rd >= 1 && W_slot.rd <= 14) {
        regs[W_slot.rd] = W_slot.result;
    }
    ++retired;
    if (retired % 128 == 0) {
        uint32_t now1 = tick + 1;
        CkptRecord rec;
        rec.core = id;
        rec.idx = (retired / 128) - 1;
        rec.dt = now1 - last_ckpt_tick;
        rec.digest = compute_reg_digest(regs, W_slot.next_pc);
        ckpts.push_back(rec);
        last_ckpt_tick = now1;
    }
    if (retired >= target_ops) {
        frozen_total = tick + 1;
        finished = true;
    }
    W_slot.valid = false;
}

static uint32_t exec_basic_alu(const DecodedInsn& insn, uint32_t a, uint32_t b) {
    switch (insn.op) {
        case OP_ADD:  return a + b;
        case OP_SUB:  return a - b;
        case OP_AND:  return a & b;
        case OP_OR:   return a | b;
        case OP_XOR:  return a ^ b;
        case OP_SLT:  return (static_cast<int32_t>(a) < static_cast<int32_t>(b)) ? 1u : 0u;
        case OP_ADDI: return a + static_cast<uint32_t>(insn.simm);
        case OP_LUI:  return (insn.uimm << 16);
        default:      return 0;
    }
}

static uint32_t exec_complex_alu(const DecodedInsn& insn, uint32_t a, uint32_t b) {
    switch (insn.op) {
        case OP_SHADD:  return (a << 2) + b;
        case OP_ROTXOR: return ((a >> 7) | (a << 25)) ^ b;
        case OP_MUL16:  return (a & 0xFFFFu) * (b & 0xFFFFu);
        case OP_SRLV:   return a >> (b & 31u);
        default:        return 0;
    }
}

void Core::step_pipeline(uint32_t /*tick*/, bool& req_div, uint8_t& div_dur_out) {
    req_div = false;
    div_dur_out = 0;
    if (finished) return;

    if (backoff_timer > 0) --backoff_timer;
    if (pref.cooldown > 0) --pref.cooldown;

    // Step 1: Advance W is already empty (cleared in step_wb).
    // Move M or X2 into W if ready!
    bool m_can_retire = M_slot.valid && (!M_slot.insn.is_mem || m_completed);
    bool x2_can_retire = X2_slot.valid;

    // Note: M and X2 never hold valid instructions from the same X1 issue cycle simultaneously,
    // except if X2 was in parallel while M stalled. X2 executes in 1 cycle; if both ready, M older?
    // Wait: M is ALWAYS older than or younger than X2?
    // Let's check: if LDW (M stalls 2 cycles) is followed by SHADD (no RAW dep):
    // While LDW stalls in M, X1 stalls structural (because X1 waits for M? Wait: if SHADD enters X2 while LDW is in M, SHADD would reach W BEFORE older LDW -> OUT-OF-ORDER RETIREMENT!).
    // DEVICE.md: "Each core issues and retires in order, at most one instruction per tick."
    // Therefore X1 -> X2 CANNOT pass an occupied M stage (or X2 waits for M to be free/advancing!).
    // Wait: check if an op in M finishes this tick -> X2 moves, else wait:
    // Actually if X2 only holds an op when M is EMPTY (since X1 emits either to M OR to X2, and cannot advance from X1 while M/X2 is stalled!), then M and X2 NEVER hold two different valid instructions at the same time!
    if (m_can_retire) {
        W_slot = M_slot;
        M_slot.valid = false;
        m_in_skid = false;
        m_completed = false;
        m_base_cycles = 0;
    } else if (x2_can_retire) {
        W_slot = X2_slot;
        X2_slot.valid = false;
    }

    // Step 2: Advance X1 -> M / X2 (and resolve branches / start DIV in X1)
    bool x1_freed = !X1_slot.valid;
    if (X1_slot.valid) {
        auto& x = X1_slot;
        if (!x.insn.valid) {
            if (!M_slot.valid && !X2_slot.valid) {
                M_slot = x;
                X1_slot.valid = false;
                x1_freed = true;
            }
            return;
        }
        // Check if M/X2 destination is clear
        bool dst_free = (!M_slot.valid && !X2_slot.valid);
        if (x.insn.is_div) {
            if (!x.div_requested) {
                x.div_dur = compute_div_dur(x.val_a, x.val_b);
                x.div_requested = true;
                if (x.insn.op == OP_DIVU) {
                    x.result = (x.val_b == 0) ? 0xFFFFFFFFu : (x.val_a / x.val_b);
                } else {
                    x.result = (x.val_b == 0) ? x.val_a : (x.val_a % x.val_b);
                }
            }
            if (!x.div_done) {
                req_div = true;
                div_dur_out = x.div_dur;
            }
            if (x.div_done && dst_free) {
                x.next_pc = (x.pc + 1) & 0x3FFu;
                M_slot = x;
                X1_slot.valid = false;
                x1_freed = true;
            }
        } else if (x.insn.is_complex) {
            if (dst_free) {
                x.result = exec_complex_alu(x.insn, x.val_a, x.val_b);
                x.next_pc = (x.pc + 1) & 0x3FFu;
                X2_slot = x;
                X1_slot.valid = false;
                x1_freed = true;
            }
        } else if (x.insn.is_ctrl) {
            if (dst_free) {
                bool actual_taken = false;
                uint32_t actual_target = (x.pc + 1) & 0x3FFu;
                if (x.insn.op == OP_BEQ) {
                    actual_taken = (x.val_a == x.val_b);
                    if (actual_taken) actual_target = x.insn.uimm & 0x3FFu;
                } else if (x.insn.op == OP_BNE) {
                    actual_taken = (x.val_a != x.val_b);
                    if (actual_taken) actual_target = x.insn.uimm & 0x3FFu;
                } else if (x.insn.op == OP_BLTU) {
                    actual_taken = (x.val_a < x.val_b);
                    if (actual_taken) actual_target = x.insn.uimm & 0x3FFu;
                } else if (x.insn.op == OP_JMP) {
                    actual_taken = true;
                    actual_target = x.insn.uimm & 0x3FFu;
                } else if (x.insn.op == OP_CALL) {
                    actual_taken = true;
                    actual_target = x.insn.uimm & 0x3FFu;
                    x.result = (x.pc + 1) & 0x3FFu;
                } else if (x.insn.op == OP_RET) {
                    actual_taken = true;
                    actual_target = x.val_a & 0x3FFu;
                }
                x.next_pc = actual_target;

                // Train branch predictor in X1
                if (x.insn.is_cond) {
                    uint8_t bim_idx = static_cast<uint8_t>(x.pc & 63u);
                    uint8_t gsh_idx = static_cast<uint8_t>((x.pc & 255u) ^ x.pred_ghr);
                    uint8_t cho_idx = static_cast<uint8_t>(x.pred_ghr & 63u);

                    bool bim_pred = (bp.bimodal[bim_idx] >= 2);
                    bool gsh_pred = (bp.gshare[gsh_idx] >= 2);
                    if (bim_pred != gsh_pred) {
                        if (gsh_pred == actual_taken) {
                            if (bp.chooser[cho_idx] < 3) ++bp.chooser[cho_idx];
                        } else {
                            if (bp.chooser[cho_idx] > 0) --bp.chooser[cho_idx];
                        }
                    }
                    if (actual_taken) {
                        if (bp.bimodal[bim_idx] < 3) ++bp.bimodal[bim_idx];
                        if (bp.gshare[gsh_idx] < 3) ++bp.gshare[gsh_idx];
                    } else {
                        if (bp.bimodal[bim_idx] > 0) --bp.bimodal[bim_idx];
                        if (bp.gshare[gsh_idx] > 0) --bp.gshare[gsh_idx];
                    }
                    if (actual_taken) {
                        uint8_t btb_idx = static_cast<uint8_t>(x.pc & 15u);
                        bp.btb[btb_idx] = BtbEntry{true, static_cast<uint8_t>((x.pc >> 4) & 0x3Fu),
                                                   static_cast<uint16_t>(actual_target), 0};
                    }
                } else {
                    // Unconditional JMP, CALL, RET
                    uint8_t btb_idx = static_cast<uint8_t>(x.pc & 15u);
                    uint8_t btype = (x.insn.op == OP_JMP) ? 1 : ((x.insn.op == OP_CALL) ? 2 : 3);
                    bp.btb[btb_idx] = BtbEntry{true, static_cast<uint8_t>((x.pc >> 4) & 0x3Fu),
                                               static_cast<uint16_t>(actual_target), btype};
                }

                bool mispred = (x.pred_taken != actual_taken) ||
                               (actual_taken && x.pred_target != actual_target);

                M_slot = x;
                X1_slot.valid = false;
                x1_freed = true;

                if (mispred) {
                    // Rollback speculative BP state & flush D, F
                    if (x.insn.is_cond) {
                        bp.ghr = static_cast<uint8_t>(((x.pred_ghr << 1) | (actual_taken ? 1u : 0u)) & 0xFFu);
                    } else {
                        bp.ghr = x.pred_ghr;
                    }
                    bp.ras_top = x.pred_ras_top;
                    bp.ras_depth = x.pred_ras_depth;
                    if (x.insn.op == OP_CALL) {
                        bp.ras_top = static_cast<uint8_t>((bp.ras_top + 1) & 3u);
                        bp.ras[bp.ras_top] = static_cast<uint16_t>((x.pc + 1) & 0x3FFu);
                        if (bp.ras_depth < 4) ++bp.ras_depth;
                    } else if (x.insn.op == OP_RET) {
                        if (bp.ras_depth > 0) {
                            bp.ras_top = static_cast<uint8_t>((bp.ras_top + 3) & 3u);
                            --bp.ras_depth;
                        }
                    }
                    D_slot.valid = false;
                    F_slot.valid = false;
                    fetch_pc = actual_target;
                    // Do not skip Step 4 (Fetch) so F fetches actual_target this tick -> exact +2 cycle redirect penalty!
                }
            }
        } else if (x.insn.is_mem) {
            if (dst_free) {
                x.next_pc = (x.pc + 1) & 0x3FFu;
                M_slot = x;
                m_in_skid = false;
                m_completed = false;
                m_base_cycles = 0;
                X1_slot.valid = false;
                x1_freed = true;
            }
        } else {
            // Basic ALU
            if (dst_free) {
                x.result = exec_basic_alu(x.insn, x.val_a, x.val_b);
                x.next_pc = (x.pc + 1) & 0x3FFu;
                M_slot = x;
                X1_slot.valid = false;
                x1_freed = true;
            }
        }
    }

    // Step 3: Advance D -> X1 (Decode + Scoreboard + Operand read with W/M bypasses)
    bool d_freed = !D_slot.valid;
    if (D_slot.valid) {
        if (!D_slot.insn.valid) {
            // Only fault if it advances into X1 (not flushed by redirect)
        }
        if (x1_freed) {
            auto& d = D_slot;
            auto is_reg_stalled = [&](uint32_t r) -> bool {
                if (r == 0 || r == 15) return false;
                // Check instruction currently in M_slot (which is still running next tick unless it just finished -> moved to W above!)
                if (M_slot.valid && M_slot.writes_rd && M_slot.rd == r) {
                    return true; // M_slot didn't finish this tick!
                }
                if (X2_slot.valid && X2_slot.writes_rd && X2_slot.rd == r) {
                    return true; // X2 didn't finish this tick!
                }
                return false;
            };
            // Wait: Check W_slot too? W_slot ALREADY finished its result, bypasses W -> X1 on next tick!
            // Note that at the moment D -> X1 happens at end of tick t:
            // Any basic ALU in X1 just moved to M_slot (with valid result! Ready for M -> X1 bypass!).
            // Any complex ALU in X1 just moved to X2_slot (NOT ready! Will execute X2 on t+1).
            // Any DIVU/LOAD in X1 just moved to M_slot (NOT ready! Will execute M on t+1).
            // Any op that ALREADY WAS in M_slot / X2_slot and finished JUST moved to W_slot (READY via W -> X1!).
            // Any op STILL stalled in M_slot is NOT ready!
            auto check_haz = [&](uint32_t r) -> bool {
                if (r == 0 || r == 15) return false;
                if (X2_slot.valid && X2_slot.writes_rd && X2_slot.rd == r) return true;
                if (M_slot.valid && M_slot.writes_rd && M_slot.rd == r) {
                    if (M_slot.insn.is_mem) return true; // loads/SCW need W (ALU & DIVU/REMU bypass M->X1)
                }
                return false;
            };
            (void)is_reg_stalled;
            bool haz = (d.insn.reads_ra && check_haz(d.insn.ra)) ||
                       (d.insn.reads_rb && check_haz(d.insn.rb));
            if (!haz) {
                auto read_op_val = [&](uint32_t r) -> uint32_t {
                    if (r == 0) return 0;
                    if (r == 15) return id;
                    if (M_slot.valid && M_slot.writes_rd && M_slot.rd == r) return M_slot.result;
                    if (W_slot.valid && W_slot.writes_rd && W_slot.rd == r) return W_slot.result;
                    return regs[r];
                };
                d.val_a = d.insn.reads_ra ? read_op_val(d.insn.ra) : 0;
                d.val_b = d.insn.reads_rb ? read_op_val(d.insn.rb) : 0;
                X1_slot = d;
                if (X1_slot.insn.is_div) {
                    X1_slot.div_dur = compute_div_dur(X1_slot.val_a, X1_slot.val_b);
                    X1_slot.div_requested = true;
                    X1_slot.div_done = false;
                    if (X1_slot.insn.op == OP_DIVU) {
                        X1_slot.result = (X1_slot.val_b == 0) ? 0xFFFFFFFFu : (X1_slot.val_a / X1_slot.val_b);
                    } else {
                        X1_slot.result = (X1_slot.val_b == 0) ? X1_slot.val_a : (X1_slot.val_a % X1_slot.val_b);
                    }
                }
                D_slot.valid = false;
                d_freed = true;
            }
        }
    }

    // Step 4: Advance F -> D and Fetch next instruction into F
    if (F_slot.valid && d_freed) {
        D_slot = F_slot;
        F_slot.valid = false;
    }
    if (!F_slot.valid && fetch_pc < kMaxWordsPerCore) {
        uint32_t raw = (*text)[fetch_pc];
        DecodedInsn insn = decode_word(raw);
        PipeSlot slot{};
        slot.valid = true;
        slot.pc = fetch_pc;
        slot.insn = insn;
        slot.writes_rd = insn.writes_rd;
        slot.rd = insn.rd;
        slot.pred_ghr = bp.ghr;
        slot.pred_ras_top = bp.ras_top;
        slot.pred_ras_depth = bp.ras_depth;
        slot.pred_taken = false;
        slot.pred_target = (fetch_pc + 1) & 0x3FFu;

        if (insn.valid && insn.is_ctrl) {
            uint8_t btb_idx = static_cast<uint8_t>(fetch_pc & 15u);
            const auto& be = bp.btb[btb_idx];
            bool btb_hit = be.valid && (be.tag == static_cast<uint8_t>((fetch_pc >> 4) & 0x3Fu));
            slot.pred_btb_hit = btb_hit;
            if (insn.is_cond) {
                uint8_t bim_idx = static_cast<uint8_t>(fetch_pc & 63u);
                uint8_t gsh_idx = static_cast<uint8_t>((fetch_pc & 255u) ^ bp.ghr);
                uint8_t cho_idx = static_cast<uint8_t>(bp.ghr & 63u);
                bool use_gshare = (bp.chooser[cho_idx] >= 2);
                bool dir_taken = use_gshare ? (bp.gshare[gsh_idx] >= 2) : (bp.bimodal[bim_idx] >= 2);
                if (btb_hit && dir_taken && be.type == 0) {
                    slot.pred_taken = true;
                    slot.pred_target = be.target;
                } else {
                    slot.pred_taken = false;
                }
                bp.ghr = static_cast<uint8_t>(((bp.ghr << 1) | (slot.pred_taken ? 1u : 0u)) & 0xFFu);
            } else if (btb_hit && insn.op == OP_JMP && be.type == 1) {
                slot.pred_taken = true;
                slot.pred_target = be.target;
            } else if (btb_hit && insn.op == OP_CALL && be.type == 2) {
                slot.pred_taken = true;
                slot.pred_target = be.target;
                bp.ras_top = static_cast<uint8_t>((bp.ras_top + 1) & 3u);
                bp.ras[bp.ras_top] = static_cast<uint16_t>((fetch_pc + 1) & 0x3FFu);
                if (bp.ras_depth < 4) ++bp.ras_depth;
            } else if (btb_hit && insn.op == OP_RET && be.type == 3 && bp.ras_depth > 0) {
                slot.pred_taken = true;
                slot.pred_target = bp.ras[bp.ras_top];
                bp.ras_top = static_cast<uint8_t>((bp.ras_top + 3) & 3u);
                --bp.ras_depth;
            }
        }
        F_slot = slot;
        fetch_pc = slot.pred_target;
    }
}

} // namespace vp
