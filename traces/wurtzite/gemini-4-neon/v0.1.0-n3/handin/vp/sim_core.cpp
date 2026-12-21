#include "sim_core.h"
#include <algorithm>
#include <cstring>

namespace sim {

namespace {

// --- DRAM & Controller Timing Constants (measured cycle-exact) ---
constexpr uint32_t T_RCD = 6;
constexpr uint32_t T_RP = 6;
constexpr uint32_t T_RAS = 14;
constexpr uint32_t T_RTP = 4;
constexpr uint32_t T_WR_PRE = 11;   // WR cmd -> PRE cmd same bank
constexpr uint32_t T_RRD_S = 3;     // ACT -> ACT diff bank group
constexpr uint32_t T_RRD_L = 5;     // ACT -> ACT same bank group
constexpr uint32_t T_FAW = 28;      // 4-ACT sliding window
constexpr uint32_t T_CCD_S = 2;     // RD->RD / WR->WR diff BG
constexpr uint32_t T_CCD_L = 4;     // RD->RD / WR->WR same BG
constexpr uint32_t T_RTW = 6;       // RD -> WR channel-wide
constexpr uint32_t T_WTR_S = 7;     // WR -> RD diff BG
constexpr uint32_t T_WTR_L = 10;    // WR -> RD same BG
constexpr uint32_t T_RD_LAT = 6;    // RD cmd -> direct data ready at core / cache
constexpr uint32_t T_WR_COMMIT = 4; // WR cmd -> dram array commit
constexpr uint32_t T_OPEN_IDLE = 13;
constexpr uint32_t T_CHAN_IDLE = 11;
constexpr uint32_t T_XP = 6;
constexpr uint32_t T_REFI = 140;
constexpr uint32_t T_RFC_PB = 16;
constexpr uint32_t T_RFC_AB = 28;
constexpr uint32_t T_RFM_SOFT = 14;
constexpr uint32_t T_RFM_DS = 22;
constexpr uint8_t  STARVE_AGE = 28;
constexpr uint8_t  RAA_SOFT_TH = 20;
constexpr uint8_t  RAA_REF_DEC = 2;
constexpr uint8_t  RAA_RFM_DEC = 12;
constexpr uint8_t  HOT_SS_TH = 8;
constexpr uint8_t  HOT_DS_NB_TH = 4;

inline int32_t sext(uint32_t val, int bits) {
    uint32_t shift = 32 - bits;
    return static_cast<int32_t>(val << shift) >> shift;
}

inline uint32_t encode_itype(uint32_t imm, uint32_t rs1, uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return ((imm & 0xfffu) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode;
}

inline uint32_t encode_stype(uint32_t imm, uint32_t rs2, uint32_t rs1, uint32_t funct3, uint32_t opcode) {
    return (((imm >> 5) & 0x7fu) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((imm & 0x1fu) << 7) | opcode;
}

inline uint32_t encode_btype(uint32_t imm, uint32_t rs2, uint32_t rs1, uint32_t funct3, uint32_t opcode) {
    return ((imm & 4096u) << 19) | ((imm & 2016u) << 20) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) |
           ((imm & 30u) << 7) | ((imm & 2048u) >> 4) | opcode;
}

inline uint32_t encode_jtype(uint32_t imm, uint32_t rd, uint32_t opcode) {
    return ((imm & 0x100000u) << 11) | ((imm & 2046u) << 20) | ((imm & 2048u) << 9) |
           (imm & 0xff000u) | (rd << 7) | opcode;
}

inline uint32_t encode_rtype(uint32_t funct7, uint32_t rs2, uint32_t rs1, uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode;
}

inline uint8_t p_bank(uint32_t p) { return static_cast<uint8_t>((p >> 6) & 3u); }
inline uint8_t p_bg(uint32_t p)   { return static_cast<uint8_t>((p >> 7) & 1u); }
inline uint16_t p_row(uint32_t p) { return static_cast<uint16_t>((p >> 8) & 0x1ffu); }
inline uint32_t p_line(uint32_t p){ return p >> 2; }

inline void plru_touch(uint8_t& plru, uint8_t way) {
    // bit0: 0->left(0,1), 1->right(2,3)
    // bit1: 0->way0, 1->way1
    // bit2: 0->way2, 1->way3
    if (way < 2) {
        plru |= 1u; // point root to right (2,3)
        if (way == 0) plru |= 2u; // point left to way1
        else          plru &= static_cast<uint8_t>(~2u); // point left to way0
    } else {
        plru &= static_cast<uint8_t>(~1u); // point root to left (0,1)
        if (way == 2) plru |= 4u; // point right to way3
        else          plru &= static_cast<uint8_t>(~4u); // point right to way2
    }
}

inline uint8_t plru_victim(const CacheSet& s) {
    for (uint8_t w = 0; w < 4; ++w) {
        if (!s.ways[w].valid) return w;
    }
    if ((s.plru & 1u) == 0) {
        return (s.plru & 2u) ? 1u : 0u;
    } else {
        return (s.plru & 4u) ? 3u : 2u;
    }
}

} // namespace

void CoreState::reset(uint32_t core_id) {
    id = core_id;
    regs.fill(0);
    halted = false;
    fetch_pc = 0;
    fetch_pending = false;
    fetch_stale = false;
    fetch_req_pc = 0;
    fetch_resp_word = 0;
    split_valid = false;
    split_lo = 0;
    split_pc = 0;
    fifo_head = 0;
    fifo_count = 0;
    for (auto& e : bp) e = BpEntry{};
    exec = ExecState{};
    retire = RetireEvent{};
    sf_head = 0;
    sf_count = 0;
    held_store_valid = false;
    held_store = DataOffer{};
    read_in_flight = false;
    read_src = ReadSrc::NONE;
    read_resp_ready = false;
    read_resp_word = 0;
    cached_wr_resp_pending = false;
    retired = 0;
    ckpt_idx = 0;
    last_ckpt_cycle = 0;
    crc = 0xffffffffu;
}

void DataCache::reset() {
    for (auto& s : sets) {
        s.plru = 0;
        for (auto& w : s.ways) w = CacheLine{};
    }
    ports[0] = CachePortSlot{};
    ports[1] = CachePortSlot{};
    refill = RefillEngine{};
    wb_buf = WriteBackBuf{};
    arb_turn = 0;
    arb_run = 0;
    p2_rd_valid = false;
    p2_rd_line_p = 0;
    p2_rd_ready_cycle = 0;
    p2_wb_line_p = 0;
    p2_wb_words.fill(0);
    p2_wb_fill = 0;
    p2_wb_ready_cycle = 0;
}

void DramBank::reset() {
    open = false;
    open_row = 0;
    next_act = 0;
    next_col = 0;
    next_pre = 0;
    next_ref = 0;
    open_idle = 0;
    raa = 0;
    for (auto& h : hot) h = HotRowEntry{};
}

void MemSystem::reset() {
    for (auto& q : queue) q = MemQueueEntry{};
    admit_ptr = 0;
    next_seq = 1;
    write_drain = false;
    burst_owner = -1;
    for (auto& b : banks) b.reset();
    next_act_bg.fill(0);
    next_act_any = 0;
    faw_hist.fill(0);
    faw_count = 0;
    next_rd_bg.fill(0);
    next_rd_any = 0;
    next_wr_bg.fill(0);
    next_wr_any = 0;
    chan_idle = 0;
    ppd = false;
    wake_until = 0;
    ref_timer = 0;
    ref_debt = 0;
    ref_drain = false;
    ref_bank_cur = 0;
    ref_pb_cnt = 0;
    for (auto& v : victims) v = VictimEntry{};
    vic_head = 0;
    vic_count = 0;
    rd_pipe.clear();
    wr_pipe.clear();
}

SimDevice::SimDevice() {
    reset();
}

void SimDevice::reset() {
    for (auto& im : imem_) im.fill(0);
    dram_.fill(0);
    cores_[0].reset(0);
    cores_[1].reset(1);
    cache_.reset();
    mem_.reset();
    cycle_ = 0;
    done_ = false;
    timeout_ = false;
    records_.clear();
}

void SimDevice::write_imem(uint32_t core_id, uint32_t word_idx, uint32_t val) {
    if (core_id < 2 && word_idx < IMEM_WORDS) {
        imem_[core_id][word_idx] = val;
    }
}

void SimDevice::write_dram(uint32_t word_idx, uint32_t val) {
    if (word_idx < DRAM_WORDS) {
        dram_[word_idx] = val;
    }
}

void SimDevice::crc_feed(uint32_t& crc, uint32_t word) {
    for (int b = 0; b < 4; ++b) {
        crc ^= (word >> (8 * b)) & 0xffu;
        for (int i = 0; i < 8; ++i) {
            uint32_t lsb = crc & 1u;
            crc >>= 1;
            if (lsb) crc ^= 0xedb88320u;
        }
    }
}

uint32_t SimDevice::merge_bytes(uint32_t old_w, uint32_t new_w, uint8_t be) {
    uint32_t mask = 0;
    for (int i = 0; i < 4; ++i) {
        if ((be >> i) & 1u) mask |= (0xffu << (8 * i));
    }
    return (old_w & ~mask) | (new_w & mask);
}

uint32_t SimDevice::extract_load(uint32_t word, uint32_t addr, uint8_t funct3) {
    uint32_t shift = (addr & 3u) * 8u;
    switch (funct3) {
        case 0: return static_cast<uint32_t>(sext((word >> shift) & 0xffu, 8));
        case 1: return static_cast<uint32_t>(sext((word >> shift) & 0xffffu, 16));
        case 2: return word;
        case 4: return (word >> shift) & 0xffu;
        case 5: return (word >> shift) & 0xffffu;
        default: return word;
    }
}

DecodedInsn SimDevice::decode_insn(uint32_t raw, uint8_t len) {
    DecodedInsn d{};
    d.len = len;
    uint32_t insn = raw;

    if (len == 2) {
        uint32_t c = raw & 0xffffu;
        uint32_t op = c & 3u;
        uint32_t f3 = (c >> 13) & 7u;
        if (op == 0) {
            if (f3 == 2 || f3 == 6) {
                uint32_t r2 = 8u + ((c >> 2) & 7u);
                uint32_t r1 = 8u + ((c >> 7) & 7u);
                uint32_t uimm = (((c >> 10) & 7u) << 3) | (((c >> 6) & 1u) << 2) | (((c >> 5) & 1u) << 6);
                insn = (f3 == 2) ? encode_itype(uimm, r1, 2, r2, 0x03)
                                 : encode_stype(uimm, r2, r1, 2, 0x23);
            } else {
                d.kind = InsnKind::ILLEGAL;
                return d;
            }
        } else if (op == 1) {
            if (f3 == 0) {
                uint32_t rd = (c >> 7) & 31u;
                int32_t imm = sext((((c >> 12) & 1u) << 5) | ((c >> 2) & 31u), 6);
                insn = (rd == 0 || imm == 0) ? 0x00000013u
                                             : encode_itype(static_cast<uint32_t>(imm), rd, 0, rd, 0x13);
            } else if (f3 == 2) {
                uint32_t rd = (c >> 7) & 31u;
                int32_t imm = sext((((c >> 12) & 1u) << 5) | ((c >> 2) & 31u), 6);
                insn = (rd == 0) ? 0x00000013u
                                 : encode_itype(static_cast<uint32_t>(imm), 0, 0, rd, 0x13);
            } else if (f3 == 5) {
                uint32_t u = (((c >> 12) & 1u) << 11) | (((c >> 11) & 1u) << 4) |
                             (((c >> 9) & 3u) << 8) | (((c >> 8) & 1u) << 10) |
                             (((c >> 7) & 1u) << 6) | (((c >> 6) & 1u) << 7) |
                             (((c >> 3) & 7u) << 1) | (((c >> 2) & 1u) << 5);
                int32_t imm = sext(u, 12);
                insn = encode_jtype(static_cast<uint32_t>(imm), 0, 0x6f);
            } else if (f3 == 6 || f3 == 7) {
                uint32_t rs1 = 8u + ((c >> 7) & 7u);
                uint32_t u = (((c >> 12) & 1u) << 8) | (((c >> 10) & 3u) << 3) |
                             (((c >> 5) & 3u) << 6) | (((c >> 3) & 3u) << 1) |
                             (((c >> 2) & 1u) << 5);
                int32_t imm = sext(u, 9);
                insn = encode_btype(static_cast<uint32_t>(imm), 0, rs1, (f3 == 6 ? 0u : 1u), 0x63);
            } else {
                d.kind = InsnKind::ILLEGAL;
                return d;
            }
        } else if (op == 2) {
            if (f3 == 4) {
                uint32_t rd = (c >> 7) & 31u;
                uint32_t rs2 = (c >> 2) & 31u;
                bool bit12 = ((c >> 12) & 1u) != 0;
                if (rs2 == 0) {
                    d.kind = InsnKind::ILLEGAL;
                    return d;
                }
                if (rd == 0) insn = 0x00000013u;
                else if (!bit12) insn = encode_rtype(0, rs2, 0, 0, rd, 0x33);
                else insn = encode_rtype(0, rs2, rd, 0, rd, 0x33);
            } else {
                d.kind = InsnKind::ILLEGAL;
                return d;
            }
        } else {
            d.kind = InsnKind::ILLEGAL;
            return d;
        }
    }

    d.expanded = insn;
    uint32_t opcode = insn & 0x7fu;
    d.rd = static_cast<uint8_t>((insn >> 7) & 31u);
    d.funct3 = static_cast<uint8_t>((insn >> 12) & 7u);
    d.rs1 = static_cast<uint8_t>((insn >> 15) & 31u);
    d.rs2 = static_cast<uint8_t>((insn >> 20) & 31u);
    d.funct7 = static_cast<uint8_t>((insn >> 25) & 127u);

    switch (opcode) {
        case 0x37:
        case 0x17:
            d.kind = InsnKind::ALU;
            d.imm = static_cast<int32_t>(insn & 0xfffff000u);
            break;
        case 0x6f: {
            d.kind = InsnKind::JAL;
            uint32_t u = (((insn >> 31) & 1u) << 20) | (((insn >> 21) & 0x3ffu) << 1) |
                         (((insn >> 20) & 1u) << 11) | (insn & 0xff000u);
            d.imm = sext(u, 21);
            break;
        }
        case 0x67:
            if (d.funct3 != 0) d.kind = InsnKind::ILLEGAL;
            else { d.kind = InsnKind::JALR; d.imm = sext(insn >> 20, 12); }
            break;
        case 0x63: {
            if (d.funct3 == 2 || d.funct3 == 3) d.kind = InsnKind::ILLEGAL;
            else {
                d.kind = InsnKind::BRANCH;
                uint32_t u = (((insn >> 31) & 1u) << 12) | (((insn >> 25) & 0x3fu) << 5) |
                             (((insn >> 8) & 0xfu) << 1) | (((insn >> 7) & 1u) << 11);
                d.imm = sext(u, 13);
            }
            break;
        }
        case 0x03:
            if (d.funct3 == 3 || d.funct3 == 6 || d.funct3 == 7) d.kind = InsnKind::ILLEGAL;
            else { d.kind = InsnKind::LOAD; d.imm = sext(insn >> 20, 12); }
            break;
        case 0x23:
            if (d.funct3 > 2) d.kind = InsnKind::ILLEGAL;
            else {
                d.kind = InsnKind::STORE;
                uint32_t u = ((insn >> 25) << 5) | ((insn >> 7) & 31u);
                d.imm = sext(u, 12);
            }
            break;
        case 0x13:
            d.imm = sext(insn >> 20, 12);
            if (d.funct3 == 1) d.kind = (d.funct7 == 0x00) ? InsnKind::ALU : InsnKind::ILLEGAL;
            else if (d.funct3 == 5) d.kind = (d.funct7 == 0x00 || d.funct7 == 0x20) ? InsnKind::ALU : InsnKind::ILLEGAL;
            else d.kind = InsnKind::ALU;
            break;
        case 0x33:
            if (d.funct7 == 0x00) d.kind = InsnKind::ALU;
            else if (d.funct7 == 0x20 && (d.funct3 == 0 || d.funct3 == 5)) d.kind = InsnKind::ALU;
            else if (d.funct7 == 0x01) d.kind = (d.funct3 < 4) ? InsnKind::MUL : InsnKind::DIV;
            else d.kind = InsnKind::ILLEGAL;
            break;
        case 0x0f:
            if (d.funct3 == 0) d.kind = InsnKind::FENCE;
            else if (d.funct3 == 1) d.kind = InsnKind::FENCE_I;
            else d.kind = InsnKind::ILLEGAL;
            break;
        case 0x73:
            d.kind = (insn == 0x00100073u) ? InsnKind::EBREAK : InsnKind::ILLEGAL;
            break;
        default:
            d.kind = InsnKind::ILLEGAL;
            break;
    }
    return d;
}

void SimDevice::enqueue_victim(uint8_t bank, uint16_t row, bool double_sided, bool forced, uint16_t agg_row) {
    // Avoid duplicating exact same pending victim; upgrade to double_sided/forced if already queued
    for (uint8_t i = 0; i < mem_.vic_count; ++i) {
        auto& v = mem_.victims[(mem_.vic_head + i) & 3u];
        if (v.valid && v.bank == bank && v.row == row) {
            if (double_sided) v.double_sided = true;
            if (forced) v.forced = true;
            return;
        }
    }
    if (mem_.vic_count < 4) {
        uint8_t tail = (mem_.vic_head + mem_.vic_count) & 3u;
        mem_.victims[tail] = VictimEntry{true, bank, row, double_sided, forced, agg_row};
        mem_.vic_count++;
    } else if (forced) {
        // Keep head if forced
        mem_.victims[mem_.vic_head].forced = true;
        if (double_sided) mem_.victims[mem_.vic_head].double_sided = true;
    }
}

void SimDevice::on_bank_activate(uint8_t bank, uint16_t row) {
    auto& b = mem_.banks[bank];
    // 6-bit saturating RAA counter (scheduler checks b.raa >= RAA_SOFT_TH directly)
    if (b.raa < 63) b.raa++;

    // 4-entry hot-row table (Misra-Gries)
    int hit = -1;
    int free_idx = -1;
    for (int i = 0; i < 4; ++i) {
        if (b.hot[i].valid && b.hot[i].row == row) { hit = i; break; }
        if (!b.hot[i].valid && free_idx < 0) free_idx = i;
    }

    int updated = -1;
    if (hit >= 0) {
        if (b.hot[hit].count < 127) b.hot[hit].count++;
        updated = hit;
    } else if (free_idx >= 0) {
        b.hot[free_idx] = HotRowEntry{true, row, 1};
        updated = free_idx;
    } else {
        // Full-table miss: decrement all counts; evict those reaching 0 and insert incoming row into first freed slot
        int nf = -1;
        for (int i = 0; i < 4; ++i) {
            if (b.hot[i].count > 0) b.hot[i].count--;
            if (b.hot[i].count == 0) {
                b.hot[i].valid = false;
                if (nf < 0) nf = i;
            }
        }
        if (nf >= 0) {
            b.hot[nf] = HotRowEntry{true, row, 1};
            updated = nf;
        }
    }

    if (updated >= 0 && b.hot[updated].count >= HOT_SS_TH && (b.hot[updated].count % HOT_SS_TH) == 0) {
        // Check r ± 2 mod 512 for double-sided neighbor >= HOT_DS_NB_TH
        uint16_t r_plus2  = static_cast<uint16_t>((row + 2u) & 0x1ffu);
        uint16_t r_minus2 = static_cast<uint16_t>((row + 510u) & 0x1ffu);
        bool ds = false;
        uint16_t ds_vic = 0;
        for (int i = 0; i < 4; ++i) {
            if (!b.hot[i].valid) continue;
            if (b.hot[i].row == r_plus2 && b.hot[i].count >= HOT_DS_NB_TH) {
                ds = true;
                ds_vic = static_cast<uint16_t>((row + 1u) & 0x1ffu);
                break;
            }
            if (b.hot[i].row == r_minus2 && b.hot[i].count >= HOT_DS_NB_TH) {
                ds = true;
                ds_vic = static_cast<uint16_t>((row + 511u) & 0x1ffu);
                break;
            }
        }
        if (ds) {
            enqueue_victim(bank, ds_vic, true, true, row);
        } else {
            enqueue_victim(bank, static_cast<uint16_t>((row + 1u) & 0x1ffu), false, false, row);
        }
    }
}

void SimDevice::on_bank_refresh(uint8_t bank, bool is_all_bank) {
    auto decay_bank = [&](uint8_t b_idx) {
        auto& b = mem_.banks[b_idx];
        // Refresh reduces RAA by RAA_REF_DEC
        b.raa = (b.raa >= RAA_REF_DEC) ? static_cast<uint8_t>(b.raa - RAA_REF_DEC) : 0;
        (void)is_all_bank;
    };
    if (is_all_bank) {
        for (uint8_t i = 0; i < 4; ++i) decay_bank(i);
    } else {
        decay_bank(bank);
    }
}

void SimDevice::deliver_mem_responses() {
    // 1. Commit due writes in wr_pipe to DRAM array
    for (auto it = mem_.wr_pipe.begin(); it != mem_.wr_pipe.end(); ) {
        if (it->valid && it->commit_cycle <= cycle_) {
            dram_[it->addr_p] = merge_bytes(dram_[it->addr_p], it->data, it->mask);
            it = mem_.wr_pipe.erase(it);
        } else {
            ++it;
        }
    }

    // 2. Deliver due reads in rd_pipe to cores (direct) or cache (Port 2 refill)
    for (auto it = mem_.rd_pipe.begin(); it != mem_.rd_pipe.end(); ) {
        if (it->valid && it->deliver_cycle <= cycle_) {
            if (it->source < 2) {
                auto& c = cores_[it->source];
                c.read_resp_ready = true;
                c.read_resp_word = it->data;
            } else {
                // Cache refill beat
                if (cache_.refill.active && cache_.refill.word_pos < 4) {
                    cache_.refill.buf[cache_.refill.word_pos] = it->data;
                    cache_.refill.word_pos++;
                    if (cache_.refill.word_pos == 4) {
                        cache_.refill.install_pending = true;
                        cache_.refill.install_ready_cycle = cycle_ + 1;
                    }
                }
            }
            it = mem_.rd_pipe.erase(it);
        } else {
            ++it;
        }
    }
}

void SimDevice::step_cache_start_of_cycle() {
    // 1. Stream write-back buffer to Port 2 staging buffer (1 word per cycle)
    if (cache_.wb_buf.valid) {
        if (cache_.p2_wb_fill == 0) {
            cache_.p2_wb_line_p = cache_.wb_buf.line_p;
        }
        if (cache_.p2_wb_fill < 4 && cache_.p2_wb_line_p == cache_.wb_buf.line_p) {
            cache_.p2_wb_words[cache_.p2_wb_fill] = cache_.wb_buf.words[cache_.wb_buf.cursor];
            cache_.p2_wb_fill++;
            cache_.wb_buf.cursor++;
            if (cache_.wb_buf.cursor == 4) {
                cache_.wb_buf.valid = false;
                cache_.p2_wb_ready_cycle = cycle_ + 1;
            }
        }
    }

    // 2. Deliver hit responses registered on previous cycle
    for (uint8_t cid = 0; cid < 2; ++cid) {
        auto& slot = cache_.ports[cid];
        if (slot.valid && slot.hit_done) {
            if (slot.is_write) {
                cores_[cid].cached_wr_resp_pending = false;
            } else {
                cores_[cid].read_resp_ready = true;
                cores_[cid].read_resp_word = slot.hit_word;
            }
            slot.valid = false;
            slot.hit_done = false;
        }
    }

    // 3. Complete pending refill installation (on cycle AFTER 4th beat arrived)
    if (cache_.refill.active && cache_.refill.install_pending && cycle_ >= cache_.refill.install_ready_cycle) {
        auto& rf = cache_.refill;
        auto& s = cache_.sets[rf.set];
        auto& line = s.ways[rf.way];
        line.valid = true;
        line.dirty = false;
        line.tag = rf.tag;
        line.words = rf.buf;
        plru_touch(s.plru, rf.way);
        rf.active = false;
        rf.install_pending = false;
        rf.sent_to_p2 = false;
    }
}

void SimDevice::step_cache_lookup_and_refill() {
    // 1. Check hits on all pending ports (including newly accepted offers on this cycle!)
    std::array<bool, 2> missed_ready{false, false};
    std::array<int, 2> hit_way_arr{-1, -1};
    for (uint8_t cid = 0; cid < 2; ++cid) {
        auto& slot = cache_.ports[cid];
        if (!slot.valid || slot.hit_done) continue;

        uint32_t line_p = slot.p_word & ~3u;
        if (cache_.wb_buf.valid && cache_.wb_buf.line_p == line_p) {
            continue;
        }
        if (cache_.p2_wb_fill > 0 && cache_.p2_wb_line_p == line_p) {
            continue;
        }

        uint8_t set_idx = static_cast<uint8_t>((slot.p_word >> 2) & 7u);
        uint16_t tag = static_cast<uint16_t>((slot.p_word >> 5) & 0x7ffu);
        auto& s = cache_.sets[set_idx];
        int hit_way = -1;
        for (int w = 0; w < 4; ++w) {
            if (s.ways[w].valid && s.ways[w].tag == tag) {
                hit_way = w;
                break;
            }
        }
        if (hit_way >= 0) {
            hit_way_arr[cid] = hit_way;
        } else if (slot.accept_cycle < cycle_) {
            missed_ready[cid] = true;
        }
    }
    // Process reads BEFORE writes on same cycle; register hit_done to deliver next cycle
    for (uint8_t cid = 0; cid < 2; ++cid) {
        if (hit_way_arr[cid] < 0) continue;
        auto& slot = cache_.ports[cid];
        if (slot.is_write) continue;
        uint8_t set_idx = static_cast<uint8_t>((slot.p_word >> 2) & 7u);
        uint8_t woff = static_cast<uint8_t>(slot.p_word & 3u);
        auto& s = cache_.sets[set_idx];
        plru_touch(s.plru, static_cast<uint8_t>(hit_way_arr[cid]));
        slot.hit_word = s.ways[hit_way_arr[cid]].words[woff];
        slot.hit_done = true;
    }
    for (uint8_t cid = 0; cid < 2; ++cid) {
        if (hit_way_arr[cid] < 0) continue;
        auto& slot = cache_.ports[cid];
        if (!slot.is_write) continue;
        uint8_t set_idx = static_cast<uint8_t>((slot.p_word >> 2) & 7u);
        uint8_t woff = static_cast<uint8_t>(slot.p_word & 3u);
        auto& s = cache_.sets[set_idx];
        plru_touch(s.plru, static_cast<uint8_t>(hit_way_arr[cid]));
        s.ways[hit_way_arr[cid]].words[woff] = merge_bytes(s.ways[hit_way_arr[cid]].words[woff], slot.data, slot.be);
        s.ways[hit_way_arr[cid]].dirty = true;
        slot.hit_done = true;
    }

    // 2. Start refill engine if idle and at least one port has a ready miss
    if (!cache_.refill.active && (missed_ready[0] || missed_ready[1])) {
        bool contest = missed_ready[0] && missed_ready[1];
        uint8_t winner = contest ? cache_.arb_turn : (missed_ready[0] ? 0u : 1u);

        const auto& slot = cache_.ports[winner];
        uint8_t set_idx = static_cast<uint8_t>((slot.p_word >> 2) & 7u);
        uint16_t tag = static_cast<uint16_t>((slot.p_word >> 5) & 0x7ffu);
        uint32_t line_p = slot.p_word & ~3u;
        auto& s = cache_.sets[set_idx];
        uint8_t way = plru_victim(s);
        auto& victim = s.ways[way];

        bool can_evict = true;
        if (victim.valid && victim.dirty) {
            if (cache_.wb_buf.valid || cache_.p2_wb_fill > 0) {
                can_evict = false;
            }
        }
        if (can_evict && !cache_.p2_rd_valid) {
            if (contest) {
                uint8_t limit = (cache_.arb_turn == 0) ? 2u : 1u;
                cache_.arb_run++;
                if (cache_.arb_run >= limit) {
                    cache_.arb_turn ^= 1u;
                    cache_.arb_run = 0;
                }
            }
            if (victim.valid && victim.dirty) {
                uint32_t vic_p = (static_cast<uint32_t>(victim.tag) << 5) | (static_cast<uint32_t>(set_idx) << 2);
                cache_.wb_buf.valid = true;
                cache_.wb_buf.line_p = vic_p;
                cache_.wb_buf.words = victim.words;
                cache_.wb_buf.cursor = 0;
            }
            victim.valid = false;
            victim.dirty = false;

            cache_.refill.active = true;
            cache_.refill.sent_to_p2 = true;
            cache_.refill.owner = winner;
            cache_.refill.set = set_idx;
            cache_.refill.way = way;
            cache_.refill.tag = tag;
            cache_.refill.line_p = line_p;
            cache_.refill.word_pos = 0;
            cache_.refill.install_pending = false;

            cache_.p2_rd_valid = true;
            cache_.p2_rd_line_p = line_p;
            cache_.p2_rd_ready_cycle = cycle_ + 1;
        }
    }
}

void SimDevice::step_core_stage1_retire_fetch_exec(CoreState& c, DataOffer& direct_offer, DataOffer& cache_offer) {
    direct_offer = DataOffer{};
    cache_offer = DataOffer{};

    // Snapshot start-of-cycle state
    bool start_fetch_pending = c.fetch_pending;
    bool start_fetch_stale = c.fetch_stale;
    uint32_t start_fetch_req_pc = c.fetch_req_pc;
    uint32_t start_fetch_resp_word = c.fetch_resp_word;
    uint32_t start_fifo_count = c.fifo_count;
    bool start_exec_active = c.exec.active;
    RetireEvent start_retire = c.retire;
    uint32_t start_sf_count = c.sf_count;
    bool start_held_store = c.held_store_valid;
    bool start_read_in_flight = c.read_in_flight;

    c.retire = RetireEvent{};

    // --- 1. Retire stage ---
    if (start_retire.valid) {
        if (c.retired >= MAX_RETIRE) {
            timeout_ = true;
            done_ = true;
            return;
        }
        if (start_retire.rd != 0) {
            c.regs[start_retire.rd] = start_retire.rd_val;
        }
        if (start_retire.is_branch) {
            uint32_t idx = (start_retire.pc >> 1) & 0xfu;
            c.bp[idx].valid = true;
            c.bp[idx].tag = start_retire.pc;
            c.bp[idx].taken = start_retire.branch_taken;
            c.bp[idx].target = start_retire.branch_target;
        }
        if (start_retire.is_store) {
            uint32_t tail = (c.sf_head + c.sf_count) & 3u;
            c.store_fifo[tail] = start_retire.store_entry;
            c.sf_count++;
        }
        crc_feed(c.crc, start_retire.pc);
        crc_feed(c.crc, start_retire.next_pc);
        crc_feed(c.crc, start_retire.expanded);
        if (start_retire.is_mem) {
            crc_feed(c.crc, start_retire.mem_addr);
            crc_feed(c.crc, start_retire.mem_val);
        }
        c.retired++;
        if ((c.retired % CKPT_INTERVAL) == 0) {
            CheckpointRecord rec{};
            rec.core = c.id;
            rec.idx = c.ckpt_idx++;
            rec.delta = cycle_ - c.last_ckpt_cycle;
            rec.crc = c.crc ^ 0xffffffffu;
            c.last_ckpt_cycle = cycle_;
            records_.push_back(rec);
        }
    }

    // --- 2. Fetch stage (only while not halted) ---
    bool push_fifo = false;
    FifoEntry pushed_fe{};
    if (!c.halted) {
        if (start_fetch_pending) {
            c.fetch_pending = false;
            c.fetch_stale = false;
            if (!start_fetch_stale) {
                uint32_t word = start_fetch_resp_word;
                if (c.split_valid) {
                    uint16_t hi = static_cast<uint16_t>(word & 0xffffu);
                    uint32_t raw = static_cast<uint32_t>(c.split_lo) | (static_cast<uint32_t>(hi) << 16);
                    uint32_t insn_pc = c.split_pc;
                    c.split_valid = false;
                    uint32_t next_pc = insn_pc + 4;
                    uint32_t idx = (insn_pc >> 1) & 0xfu;
                    DecodedInsn dec = decode_insn(raw, 4);
                    if (dec.kind == InsnKind::BRANCH && c.bp[idx].valid && c.bp[idx].tag == insn_pc && c.bp[idx].taken) {
                        next_pc = c.bp[idx].target;
                    }
                    pushed_fe = FifoEntry{insn_pc, raw, next_pc, 4};
                    push_fifo = true;
                    c.fetch_pc = next_pc;
                } else {
                    uint32_t insn_pc = start_fetch_req_pc;
                    bool hi_half = ((insn_pc >> 1) & 1u) != 0;
                    uint16_t hw = hi_half ? static_cast<uint16_t>(word >> 16) : static_cast<uint16_t>(word & 0xffffu);
                    if ((hw & 3u) != 3u) {
                        uint32_t next_pc = insn_pc + 2;
                        uint32_t idx = (insn_pc >> 1) & 0xfu;
                        DecodedInsn dec = decode_insn(hw, 2);
                        if (dec.kind == InsnKind::BRANCH && c.bp[idx].valid && c.bp[idx].tag == insn_pc && c.bp[idx].taken) {
                            next_pc = c.bp[idx].target;
                        }
                        pushed_fe = FifoEntry{insn_pc, hw, next_pc, 2};
                        push_fifo = true;
                        c.fetch_pc = next_pc;
                    } else if (!hi_half) {
                        uint32_t next_pc = insn_pc + 4;
                        uint32_t idx = (insn_pc >> 1) & 0xfu;
                        DecodedInsn dec = decode_insn(word, 4);
                        if (dec.kind == InsnKind::BRANCH && c.bp[idx].valid && c.bp[idx].tag == insn_pc && c.bp[idx].taken) {
                            next_pc = c.bp[idx].target;
                        }
                        pushed_fe = FifoEntry{insn_pc, word, next_pc, 4};
                        push_fifo = true;
                        c.fetch_pc = next_pc;
                    } else {
                        c.split_valid = true;
                        c.split_lo = hw;
                        c.split_pc = insn_pc;
                        c.fetch_pc = insn_pc + 2;
                    }
                }
            }
        } else if (start_fifo_count < 4) {
            c.fetch_pending = true;
            c.fetch_stale = false;
            c.fetch_req_pc = c.fetch_pc;
            uint32_t widx = (c.fetch_pc >> 2) & 0xfffu;
            c.fetch_resp_word = imem_[c.id][widx];
        }
    }

    // --- 3. Execute / Issue stage ---
    bool redirect = false;
    uint32_t redirect_pc = 0;
    bool load_offers_port = false;
    DataOffer load_offer{};

    if (!c.halted) {
        if (start_exec_active) {
            auto& ex = c.exec;
            const auto& dec = ex.dec;

            if (dec.kind == InsnKind::MUL) {
                bool done_exec = false;
                if (!ex.iter_active) {
                    ex.iter_active = true;
                    uint32_t mag = ex.rs2_val;
                    if (dec.funct3 == 1 && static_cast<int32_t>(mag) < 0) mag = 0u - mag;
                    ex.mul_mag = mag;
                } else {
                    ex.mul_mag >>= 1;
                    if (ex.mul_mag == 0) {
                        done_exec = true;
                        ex.iter_active = false;
                    }
                }
                if (done_exec) {
                    if (dec.funct3 == 0) {
                        ex.result = static_cast<uint32_t>(static_cast<uint64_t>(ex.rs1_val) * static_cast<uint64_t>(ex.rs2_val));
                    } else if (dec.funct3 == 1) {
                        int64_t a = static_cast<int32_t>(ex.rs1_val);
                        int64_t b = static_cast<int32_t>(ex.rs2_val);
                        ex.result = static_cast<uint32_t>(static_cast<uint64_t>(a * b) >> 32);
                    } else if (dec.funct3 == 2) {
                        int64_t a = static_cast<int32_t>(ex.rs1_val);
                        uint64_t b = static_cast<uint64_t>(ex.rs2_val);
                        int64_t prod = a * static_cast<int64_t>(b);
                        ex.result = static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32);
                    } else {
                        ex.result = static_cast<uint32_t>((static_cast<uint64_t>(ex.rs1_val) * static_cast<uint64_t>(ex.rs2_val)) >> 32);
                    }
                    RetireEvent re{};
                    re.valid = true;
                    re.pc = ex.fe.pc;
                    re.next_pc = ex.fe.pc + ex.fe.len;
                    re.expanded = dec.expanded;
                    re.rd = dec.rd;
                    re.rd_val = ex.result;
                    c.retire = re;
                    c.exec.active = false;
                }
            } else if (dec.kind == InsnKind::DIV) {
                bool done_exec = false;
                if (!ex.iter_active) {
                    ex.iter_active = true;
                    ex.iter_rem = 32;
                } else {
                    ex.iter_rem--;
                    if (ex.iter_rem == 0) {
                        done_exec = true;
                        ex.iter_active = false;
                    }
                }
                if (done_exec) {
                    uint32_t a = ex.rs1_val, b = ex.rs2_val;
                    uint32_t q = 0, r = 0;
                    if (dec.funct3 == 4 || dec.funct3 == 6) {
                        int32_t sa = static_cast<int32_t>(a), sb = static_cast<int32_t>(b);
                        if (sb == 0) { q = 0xffffffffu; r = a; }
                        else if (sa == INT32_MIN && sb == -1) { q = static_cast<uint32_t>(INT32_MIN); r = 0; }
                        else { q = static_cast<uint32_t>(sa / sb); r = static_cast<uint32_t>(sa % sb); }
                        ex.result = (dec.funct3 == 4) ? q : r;
                    } else {
                        if (b == 0) { q = 0xffffffffu; r = a; }
                        else { q = a / b; r = a % b; }
                        ex.result = (dec.funct3 == 5) ? q : r;
                    }
                    RetireEvent re{};
                    re.valid = true;
                    re.pc = ex.fe.pc;
                    re.next_pc = ex.fe.pc + ex.fe.len;
                    re.expanded = dec.expanded;
                    re.rd = dec.rd;
                    re.rd_val = ex.result;
                    c.retire = re;
                    c.exec.active = false;
                }
            } else if (dec.kind == InsnKind::LOAD) {
                if (ex.load_waiting) {
                    // Check if response arrived (or unmapped)
                    if (c.read_in_flight && c.read_src == ReadSrc::UNMAPPED) {
                        uint32_t merged = merge_bytes(0, ex.load_fwd_data, ex.load_fwd_mask);
                        uint32_t val = extract_load(merged, ex.load_addr, dec.funct3);
                        RetireEvent re{};
                        re.valid = true;
                        re.is_mem = true;
                        re.pc = ex.fe.pc;
                        re.next_pc = ex.fe.pc + ex.fe.len;
                        re.expanded = dec.expanded;
                        re.mem_addr = ex.load_addr;
                        re.mem_val = val;
                        re.rd = dec.rd;
                        re.rd_val = val;
                        c.retire = re;
                        c.read_in_flight = false;
                        c.read_src = ReadSrc::NONE;
                        c.exec.active = false;
                        ex.load_waiting = false;
                    } else if (c.read_in_flight && c.read_resp_ready) {
                        uint32_t merged = merge_bytes(c.read_resp_word, ex.load_fwd_data, ex.load_fwd_mask);
                        uint32_t val = extract_load(merged, ex.load_addr, dec.funct3);
                        RetireEvent re{};
                        re.valid = true;
                        re.is_mem = true;
                        re.pc = ex.fe.pc;
                        re.next_pc = ex.fe.pc + ex.fe.len;
                        re.expanded = dec.expanded;
                        re.mem_addr = ex.load_addr;
                        re.mem_val = val;
                        re.rd = dec.rd;
                        re.rd_val = val;
                        c.retire = re;
                        c.read_in_flight = false;
                        c.read_src = ReadSrc::NONE;
                        c.read_resp_ready = false;
                        c.exec.active = false;
                        ex.load_waiting = false;
                    } else if (!c.read_in_flight) {
                        // Still waiting to offer load to port (because held_store or port refused earlier)
                        uint32_t hi = ex.load_addr >> 28;
                        if (!start_held_store) {
                            load_offers_port = true;
                            load_offer = DataOffer{true, false, static_cast<uint8_t>(hi), ex.load_addr & ~3u, 0, 0xfu};
                        }
                    }
                } else {
                    // First execute cycle of LOAD
                    uint32_t addr = ex.rs1_val + static_cast<uint32_t>(dec.imm);
                    uint32_t align = (dec.funct3 == 0 || dec.funct3 == 4) ? 1u : ((dec.funct3 == 1 || dec.funct3 == 5) ? 2u : 4u);
                    if ((addr & (align - 1u)) != 0) {
                        redirect = true;
                        redirect_pc = 0;
                        c.exec.active = false;
                    } else {
                        uint32_t hi = addr >> 28;
                        uint32_t waddr = addr & ~3u;
                        uint8_t fwd_mask = 0;
                        uint32_t fwd_data = 0;
                        // Scan store FIFO oldest to newest (including unmapped stores)
                        for (uint32_t i = 0; i < c.sf_count; ++i) {
                            const auto& se = c.store_fifo[(c.sf_head + i) & 3u];
                            if (se.word_addr == waddr) {
                                fwd_data = merge_bytes(fwd_data, se.data, se.be);
                                fwd_mask |= se.be;
                            }
                        }
                        if (fwd_mask == 0xfu) {
                            // Full-word local forwarding! Completes in 0 extra cycles!
                            uint32_t val = extract_load(fwd_data, addr, dec.funct3);
                            RetireEvent re{};
                            re.valid = true;
                            re.is_mem = true;
                            re.pc = ex.fe.pc;
                            re.next_pc = ex.fe.pc + ex.fe.len;
                            re.expanded = dec.expanded;
                            re.mem_addr = addr;
                            re.mem_val = val;
                            re.rd = dec.rd;
                            re.rd_val = val;
                            c.retire = re;
                            c.exec.active = false;
                        } else {
                            ex.load_waiting = true;
                            ex.load_addr = addr;
                            ex.load_fwd_mask = fwd_mask;
                            ex.load_fwd_data = fwd_data;
                            if (!start_held_store) {
                                load_offers_port = true;
                                load_offer = DataOffer{true, false, static_cast<uint8_t>(hi), waddr, 0, 0xfu};
                            }
                        }
                    }
                }
            } else if (dec.kind == InsnKind::STORE) {
                uint32_t addr = ex.rs1_val + static_cast<uint32_t>(dec.imm);
                uint32_t align = (dec.funct3 == 0) ? 1u : ((dec.funct3 == 1) ? 2u : 4u);
                if ((addr & (align - 1u)) != 0) {
                    redirect = true;
                    redirect_pc = 0;
                    c.exec.active = false;
                }
                // Mapped/unmapped store FIFO space check handled in step_core_post_admit_fence() after port acceptance!
            } else if (dec.kind == InsnKind::FENCE || dec.kind == InsnKind::FENCE_I) {
                // Handled in step_core_post_admit_fence() after port acceptance on this cycle!
            } else if (dec.kind == InsnKind::EBREAK) {
                c.halted = true;
                c.exec.active = false;
                c.fifo_count = 0;
                c.fifo_head = 0;
                c.split_valid = false;
                if (c.fetch_pending) c.fetch_stale = true;
            } else if (dec.kind == InsnKind::ILLEGAL) {
                redirect = true;
                redirect_pc = 0;
                c.exec.active = false;
            } else {
                // Single-cycle ALU / JAL / JALR / BRANCH
                uint32_t pc = ex.fe.pc;
                uint32_t seq_pc = pc + ex.fe.len;
                uint32_t next_pc = seq_pc;
                uint32_t rd_val = 0;
                uint8_t rd = 0;
                bool is_branch = false;
                bool branch_taken = false;
                uint32_t branch_target = 0;

                if (dec.kind == InsnKind::ALU) {
                    uint32_t opcode = dec.expanded & 0x7fu;
                    uint32_t a = ex.rs1_val;
                    uint32_t b = (opcode == 0x13) ? static_cast<uint32_t>(dec.imm) : ex.rs2_val;
                    rd = dec.rd;
                    if (opcode == 0x37) rd_val = static_cast<uint32_t>(dec.imm);
                    else if (opcode == 0x17) rd_val = pc + static_cast<uint32_t>(dec.imm);
                    else {
                        switch (dec.funct3) {
                            case 0: rd_val = (opcode == 0x33 && dec.funct7 == 0x20) ? (a - b) : (a + b); break;
                            case 1: rd_val = a << (b & 31u); break;
                            case 2: rd_val = (static_cast<int32_t>(a) < static_cast<int32_t>(b)) ? 1u : 0u; break;
                            case 3: rd_val = (a < b) ? 1u : 0u; break;
                            case 4: rd_val = a ^ b; break;
                            case 5:
                                if ((opcode == 0x33 && dec.funct7 == 0x20) || (opcode == 0x13 && dec.funct7 == 0x20))
                                    rd_val = static_cast<uint32_t>(static_cast<int32_t>(a) >> (b & 31u));
                                else
                                    rd_val = a >> (b & 31u);
                                break;
                            case 6: rd_val = a | b; break;
                            case 7: rd_val = a & b; break;
                        }
                    }
                } else if (dec.kind == InsnKind::JAL) {
                    rd = dec.rd;
                    rd_val = seq_pc;
                    next_pc = pc + static_cast<uint32_t>(dec.imm);
                } else if (dec.kind == InsnKind::JALR) {
                    rd = dec.rd;
                    rd_val = seq_pc;
                    next_pc = (ex.rs1_val + static_cast<uint32_t>(dec.imm)) & ~1u;
                } else if (dec.kind == InsnKind::BRANCH) {
                    is_branch = true;
                    uint32_t a = ex.rs1_val, b = ex.rs2_val;
                    switch (dec.funct3) {
                        case 0: branch_taken = (a == b); break;
                        case 1: branch_taken = (a != b); break;
                        case 4: branch_taken = (static_cast<int32_t>(a) < static_cast<int32_t>(b)); break;
                        case 5: branch_taken = (static_cast<int32_t>(a) >= static_cast<int32_t>(b)); break;
                        case 6: branch_taken = (a < b); break;
                        case 7: branch_taken = (a >= b); break;
                    }
                    branch_target = pc + static_cast<uint32_t>(dec.imm);
                    next_pc = branch_taken ? branch_target : seq_pc;
                }

                RetireEvent re{};
                re.valid = true;
                re.is_branch = is_branch;
                re.branch_taken = branch_taken;
                re.pc = pc;
                re.next_pc = next_pc;
                re.expanded = dec.expanded;
                re.branch_target = branch_target;
                re.rd = rd;
                re.rd_val = rd_val;
                c.retire = re;
                if (next_pc != ex.fe.pred_next_pc) {
                    redirect = true;
                    redirect_pc = next_pc;
                }
                c.exec.active = false;
            }
        } else if (start_fifo_count > 0) {
            FifoEntry fe = c.fifo[c.fifo_head];
            c.fifo_head = (c.fifo_head + 1u) & 3u;
            c.fifo_count--;

            c.exec = ExecState{};
            c.exec.active = true;
            c.exec.fe = fe;
            c.exec.dec = decode_insn(fe.raw, fe.len);
            c.exec.rs1_val = c.regs[c.exec.dec.rs1];
            c.exec.rs2_val = c.regs[c.exec.dec.rs2];
        }

        if (push_fifo && !redirect) {
            uint32_t tail = (c.fifo_head + c.fifo_count) & 3u;
            c.fifo[tail] = pushed_fe;
            c.fifo_count++;
        }

        if (redirect) {
            c.fifo_head = 0;
            c.fifo_count = 0;
            c.split_valid = false;
            c.fetch_pc = redirect_pc;
            if (c.fetch_pending) c.fetch_stale = true;
        }
    }

    // --- 4. Form single data port offer (held store > load > store FIFO head from start of cycle) ---
    DataOffer offer{};
    if (start_held_store) {
        offer = c.held_store;
    } else if (load_offers_port) {
        offer = load_offer;
    } else if (start_sf_count > 0 && !start_read_in_flight) {
        // Note: store that just entered FIFO at retire this cycle waits until next cycle!
        // Also, posted stores wait while a load read is in flight on this core's data port.
        const auto& se = c.store_fifo[c.sf_head];
        offer = DataOffer{true, true, se.path, se.word_addr, se.data, se.be};
    }

    if (offer.valid) {
        if (offer.path == 1) cache_offer = offer;
        else if (offer.path == 2) direct_offer = offer;
        else {
            // Unmapped port is always ready: discards stores and schedules 0-value read response
            if (offer.is_write) {
                c.sf_head = (c.sf_head + 1u) & 3u;
                c.sf_count--;
                c.held_store_valid = false;
            } else {
                c.read_in_flight = true;
                c.read_src = ReadSrc::UNMAPPED;
            }
        }
    }
}

void SimDevice::accept_cache_offers(const std::array<DataOffer, 2>& cache_offers) {
    for (uint8_t cid = 0; cid < 2; ++cid) {
        const auto& off = cache_offers[cid];
        if (!off.valid) continue;
        auto& c = cores_[cid];
        auto& slot = cache_.ports[cid];

        if (!slot.valid) {
            // Cache port accepts request!
            slot.valid = true;
            slot.is_write = off.is_write;
            slot.hit_done = false;
            slot.p_word = (off.word_addr >> 2) & 0xffffu;
            slot.data = off.data;
            slot.be = off.be;
            slot.accept_cycle = cycle_;

            if (off.is_write) {
                c.sf_head = (c.sf_head + 1u) & 3u;
                c.sf_count--;
                c.held_store_valid = false;
                c.cached_wr_resp_pending = true;
            } else {
                c.read_in_flight = true;
                c.read_src = ReadSrc::CACHED;
            }
        } else {
            // Refused! If store, hold offer until accepted
            if (off.is_write && !c.held_store_valid) {
                c.held_store_valid = true;
                c.held_store = off;
            }
        }
    }
}

void SimDevice::step_mem_admit(const std::array<DataOffer, 2>& direct_offers) {
    // Three ports: 0 = Core 0 direct, 1 = Core 1 direct, 2 = Cache (refill or full 4-word WB staging)
    // Each port can admit at most 1 transaction per clock, up to free entries in 8-entry queue.
    // Rotating admission pointer tracks the three ports.
    auto find_free_slot = [&]() -> int {
        for (int i = 0; i < 8; ++i) {
            if (!mem_.queue[i].valid && cycle_ >= mem_.queue[i].reusable_cycle) return i;
        }
        return -1;
    };

    bool req[3];
    req[0] = direct_offers[0].valid;
    req[1] = direct_offers[1].valid;
    // Port 2: prioritize WB staging if full (4 words) or refill (registered 1 cycle after ready)
    bool p2_wb_ready = (cache_.p2_wb_fill == 4) && (cycle_ >= cache_.p2_wb_ready_cycle);
    bool p2_rd_ready = cache_.p2_rd_valid && (cycle_ >= cache_.p2_rd_ready_cycle);
    req[2] = p2_wb_ready || p2_rd_ready;

    uint8_t start_ptr = mem_.admit_ptr;
    bool admitted[3]{false, false, false};
    int last_admitted = -1;

    for (int k = 0; k < 3; ++k) {
        uint8_t p = static_cast<uint8_t>((start_ptr + k) % 3);
        if (!req[p]) continue;
        int slot_idx = find_free_slot();
        if (slot_idx < 0) break;

        auto& qe = mem_.queue[slot_idx];
        qe = MemQueueEntry{};
        qe.valid = true;
        qe.source = p;
        qe.age = 0;
        qe.beat_idx = 0;
        qe.seq = mem_.next_seq++;

        if (p < 2) {
            const auto& off = direct_offers[p];
            qe.is_write = off.is_write;
            qe.is_burst = false;
            qe.addr_p = 0x10000u | ((off.word_addr >> 2) & 0xffffu);
            qe.data[0] = off.data;
            qe.mask[0] = off.be;
            auto& c = cores_[p];
            if (off.is_write) {
                c.sf_head = (c.sf_head + 1u) & 3u;
                c.sf_count--;
                c.held_store_valid = false;
            } else {
                c.read_in_flight = true;
                c.read_src = ReadSrc::DIRECT;
            }
        } else {
            // Port 2: WB staging vs refill
            if (p2_wb_ready) {
                qe.is_write = true;
                qe.is_burst = true;
                qe.addr_p = cache_.p2_wb_line_p;
                qe.data = cache_.p2_wb_words;
                qe.mask = {0xfu, 0xfu, 0xfu, 0xfu};
                cache_.p2_wb_fill = 0;
            } else {
                qe.is_write = false;
                qe.is_burst = true;
                qe.addr_p = cache_.p2_rd_line_p;
                qe.mask = {0xfu, 0xfu, 0xfu, 0xfu};
                cache_.p2_rd_valid = false;
            }
        }
        admitted[p] = true;
        last_admitted = p;
    }

    if (last_admitted >= 0) {
        mem_.admit_ptr = static_cast<uint8_t>((last_admitted + 1) % 3);
    }

    // Any refused direct store must be held!
    for (uint8_t p = 0; p < 2; ++p) {
        if (direct_offers[p].valid && !admitted[p] && direct_offers[p].is_write) {
            if (!cores_[p].held_store_valid) {
                cores_[p].held_store_valid = true;
                cores_[p].held_store = direct_offers[p];
            }
        }
    }
}

void SimDevice::step_core_post_admit_fence(CoreState& c, bool was_exec_active) {
    if (c.halted || !was_exec_active || !c.exec.active) return;
    const auto& dec = c.exec.dec;
    if (dec.kind == InsnKind::STORE) {
        const auto& ex = c.exec;
        uint32_t addr = ex.rs1_val + static_cast<uint32_t>(dec.imm);
        uint32_t hi = addr >> 28;
        uint8_t path = static_cast<uint8_t>(hi);
        if (c.sf_count < 4) {
            uint32_t lane = addr & 3u;
            uint8_t be = 0;
            uint32_t mem_val = 0;
            uint32_t shifted = 0;
            if (dec.funct3 == 0) {
                mem_val = ex.rs2_val & 0xffu;
                be = static_cast<uint8_t>(1u << lane);
                shifted = mem_val << (lane * 8u);
            } else if (dec.funct3 == 1) {
                mem_val = ex.rs2_val & 0xffffu;
                be = static_cast<uint8_t>(3u << lane);
                shifted = mem_val << (lane * 8u);
            } else {
                mem_val = ex.rs2_val;
                be = 0xfu;
                shifted = mem_val;
            }
            RetireEvent re{};
            re.valid = true;
            re.is_mem = true;
            re.is_store = true;
            re.pc = ex.fe.pc;
            re.next_pc = ex.fe.pc + ex.fe.len;
            re.expanded = dec.expanded;
            re.mem_addr = addr;
            re.mem_val = mem_val;
            re.store_entry = StoreFifoEntry{addr & ~3u, shifted, be, path};
            c.retire = re;
            c.exec.active = false;
        }
        return;
    }
    if (dec.kind != InsnKind::FENCE && dec.kind != InsnKind::FENCE_I) return;
    // Check if store FIFO is now empty (including store accepted on this cycle!)
    if (c.sf_count == 0 && !c.held_store_valid) {
        RetireEvent re{};
        re.valid = true;
        re.pc = c.exec.fe.pc;
        re.next_pc = c.exec.fe.pc + c.exec.fe.len;
        re.expanded = dec.expanded;
        c.retire = re;
        if (dec.kind == InsnKind::FENCE_I) {
            c.fifo_head = 0;
            c.fifo_count = 0;
            c.split_valid = false;
            c.fetch_pc = re.next_pc;
            if (c.fetch_pending) c.fetch_stale = true;
        }
        c.exec.active = false;
    }
}

void SimDevice::step_mem_scheduler() {
    // 1. Periodic refresh timer (always ticks, even in PPD!)
    // Ticks at end of cycle 140 -> triggers on cycle 141!
    // Check: cycle_ == 1..140 -> ref_timer increments 0..139 -> on cycle 141 ref_timer == 140!
    if (mem_.ref_timer >= T_REFI) {
        mem_.ref_timer = 0;
        if (mem_.ref_debt < 7) mem_.ref_debt++;
    }
    mem_.ref_timer++;

    // Update refresh drain latch (ON at >= 4, OFF at <= 1)
    if (mem_.ref_debt >= 4) mem_.ref_drain = true;
    else if (mem_.ref_debt <= 1) mem_.ref_drain = false;

    // Count reads and writes in queue
    int q_count = 0, wr_count = 0, rd_count = 0;
    for (int i = 0; i < 8; ++i) {
        if (mem_.queue[i].valid) {
            q_count++;
            if (mem_.queue[i].is_write) wr_count++;
            else rd_count++;
        }
    }

    // Write-drain hysteresis bit (HI = 5 or no reads pending, LO = 1)
    if (wr_count >= 5 || (rd_count == 0 && wr_count > 0)) mem_.write_drain = true;
    else if (wr_count <= 1) mem_.write_drain = false;

    // Check if forced TRR or drain refresh needs wake
    bool has_forced_vic = false;
    for (uint8_t i = 0; i < mem_.vic_count; ++i) {
        if (mem_.victims[(mem_.vic_head + i) & 3u].forced) has_forced_vic = true;
    }
    bool need_wake = (q_count > 0) || mem_.ref_drain || has_forced_vic;

    // 2. Power-down state machine
    if (mem_.ppd) {
        if (need_wake) {
            mem_.ppd = false;
            mem_.wake_until = cycle_ + T_XP;
            mem_.chan_idle = 0;
        }
        // While waking or in PPD, no commands can issue on this cycle
        goto end_of_cycle_updates;
    }
    if (cycle_ < mem_.wake_until) {
        mem_.chan_idle = 0;
        goto end_of_cycle_updates;
    }

    {
        bool cmd_issued = false;

        // Helper: check if ACT is globally allowed (tRRD_S, tRRD_L, tFAW)
        auto can_act_global = [&](uint8_t b) -> bool {
            uint8_t bg = b >> 1;
            if (cycle_ < mem_.next_act_any) return false;
            if (cycle_ < mem_.next_act_bg[bg]) return false;
            if (mem_.faw_count >= 4 && cycle_ < mem_.faw_hist[0] + T_FAW) return false;
            return true;
        };
        auto record_act = [&](uint8_t b, uint16_t row) {
            auto& bk = mem_.banks[b];
            bk.open = true;
            bk.open_row = row;
            bk.open_idle = 0;
            bk.next_col = cycle_ + T_RCD;
            bk.next_pre = std::max(bk.next_pre, cycle_ + T_RAS);
            mem_.next_act_any = cycle_ + T_RRD_S;
            mem_.next_act_bg[b >> 1] = cycle_ + T_RRD_L;
            if (mem_.faw_count < 4) {
                mem_.faw_hist[mem_.faw_count++] = cycle_;
            } else {
                mem_.faw_hist[0] = mem_.faw_hist[1];
                mem_.faw_hist[1] = mem_.faw_hist[2];
                mem_.faw_hist[2] = mem_.faw_hist[3];
                mem_.faw_hist[3] = cycle_;
            }
            on_bank_activate(b, row);
        };
        auto record_pre = [&](uint8_t b) {
            auto& bk = mem_.banks[b];
            bk.open = false;
            bk.open_idle = 0;
            bk.next_act = std::max(bk.next_act, cycle_ + T_RP);
            bk.next_ref = std::max(bk.next_ref, cycle_ + T_RP);
        };

        // --- Priority 1: Forced Refresh Drain (REFab) ---
        if (mem_.ref_drain && mem_.burst_owner < 0) {
            bool all_closed_ready = true;
            int open_bank = -1;
            for (int b = 0; b < 4; ++b) {
                if (mem_.banks[b].open) {
                    all_closed_ready = false;
                    if (open_bank < 0 && cycle_ >= mem_.banks[b].next_pre) open_bank = b;
                } else if (cycle_ < mem_.banks[b].next_ref) {
                    all_closed_ready = false;
                }
            }
            if (all_closed_ready) {
                for (int b = 0; b < 4; ++b) {
                    mem_.banks[b].next_act = std::max(mem_.banks[b].next_act, cycle_ + T_RFC_AB);
                    mem_.banks[b].next_ref = std::max(mem_.banks[b].next_ref, cycle_ + T_RFC_AB);
                }
                on_bank_refresh(0, true);
                if (mem_.ref_debt > 0) mem_.ref_debt--;
                if (mem_.ref_debt <= 1) mem_.ref_drain = false;
                cmd_issued = true;
            } else if (open_bank >= 0) {
                record_pre(static_cast<uint8_t>(open_bank));
                cmd_issued = true;
            } else {
                // Wait for open banks to finish tRAS/tWR or tRP/tRFC
                cmd_issued = true; // blocks normal commands while drain latch active!
            }
        }

        // --- Priority 2: Forced TRR (Double-sided victim!) ---
        if (!cmd_issued && mem_.vic_count > 0 && mem_.burst_owner < 0) {
            int f_idx = -1;
            for (uint8_t i = 0; i < mem_.vic_count; ++i) {
                uint8_t idx = (mem_.vic_head + i) & 3u;
                if (mem_.victims[idx].valid && mem_.victims[idx].forced) {
                    f_idx = idx;
                    break;
                }
            }
            if (f_idx >= 0) {
                auto& vic = mem_.victims[f_idx];
                auto& bk = mem_.banks[vic.bank];
                if (bk.open) {
                    if (cycle_ >= bk.next_pre) {
                        record_pre(vic.bank);
                        cmd_issued = true;
                    }
                    // Note: blocks bank's normal col commands!
                } else if (cycle_ >= bk.next_ref) {
                    uint32_t lat = vic.double_sided ? T_RFM_DS : T_RFM_SOFT;
                    bk.next_act = std::max(bk.next_act, cycle_ + lat);
                    bk.next_ref = std::max(bk.next_ref, cycle_ + lat);
                    bk.raa = (bk.raa >= RAA_RFM_DEC) ? static_cast<uint8_t>(bk.raa - RAA_RFM_DEC) : 0;
                    mem_.ref_bank_cur = static_cast<uint8_t>((vic.bank + 1u) & 3u);
                    // Halve aggressor row's hot-row count upon TRR execution
                    for (int h = 0; h < 4; ++h) {
                        if (bk.hot[h].valid && bk.hot[h].row == vic.agg_row) {
                            bk.hot[h].count >>= 1;
                            if (bk.hot[h].count == 0) bk.hot[h].valid = false;
                        }
                    }
                    // Remove victim from queue
                    vic.valid = false;
                    // Compact victim queue
                    std::array<VictimEntry, 4> tmp{};
                    uint8_t nc = 0;
                    for (uint8_t i = 0; i < mem_.vic_count; ++i) {
                        auto e = mem_.victims[(mem_.vic_head + i) & 3u];
                        if (e.valid) tmp[nc++] = e;
                    }
                    mem_.victims = tmp;
                    mem_.vic_head = 0;
                    mem_.vic_count = nc;
                    cmd_issued = true;
                }
            }
        }

        // --- Priority 3: Check starving requests BEFORE soft REFpb / soft TRR! ---
        auto has_same_line_older = [&](int idx) -> bool {
            const auto& e = mem_.queue[idx];
            uint32_t line = p_line(e.addr_p);
            for (int j = 0; j < 8; ++j) {
                if (j == idx || !mem_.queue[j].valid) continue;
                if (mem_.queue[j].seq < e.seq && p_line(mem_.queue[j].addr_p) == line) {
                    return true;
                }
            }
            return false;
        };

        auto bank_blocked_by_forced_vic = [&](uint8_t b) -> bool {
            for (uint8_t i = 0; i < mem_.vic_count; ++i) {
                const auto& v = mem_.victims[(mem_.vic_head + i) & 3u];
                if (v.valid && v.forced && v.bank == b) return true;
            }
            return false;
        };

        auto can_issue_col = [&](int idx) -> bool {
            const auto& e = mem_.queue[idx];
            if (!e.valid || has_same_line_older(idx)) return false;
            uint8_t b = p_bank(e.addr_p);
            uint8_t bg = p_bg(e.addr_p);
            uint16_t row = p_row(e.addr_p);
            if (idx != mem_.burst_owner && bank_blocked_by_forced_vic(b)) return false;
            const auto& bk = mem_.banks[b];
            if (!bk.open || bk.open_row != row) return false;
            if (cycle_ < bk.next_col) return false;
            if (e.is_write) {
                if (cycle_ < mem_.next_wr_any || cycle_ < mem_.next_wr_bg[bg]) return false;
            } else {
                if (cycle_ < mem_.next_rd_any || cycle_ < mem_.next_rd_bg[bg]) return false;
            }
            return true;
        };

        auto issue_col = [&](int idx) {
            auto& e = mem_.queue[idx];
            uint8_t b = p_bank(e.addr_p);
            uint8_t bg = p_bg(e.addr_p);
            auto& bk = mem_.banks[b];
            bk.open_idle = 0;
            uint8_t beat = e.beat_idx;
            uint32_t beat_p = e.addr_p + beat;

            if (e.is_write) {
                bk.next_pre = std::max(bk.next_pre, cycle_ + T_WR_PRE);
                mem_.next_wr_any = std::max(mem_.next_wr_any, cycle_ + T_CCD_S);
                mem_.next_wr_bg[bg] = std::max(mem_.next_wr_bg[bg], cycle_ + T_CCD_L);
                mem_.next_rd_any = std::max(mem_.next_rd_any, cycle_ + T_WTR_S);
                mem_.next_rd_bg[bg] = std::max(mem_.next_rd_bg[bg], cycle_ + T_WTR_L);
                mem_.wr_pipe.push_back(WritePipeEntry{true, beat_p, e.data[beat], e.mask[beat], cycle_ + T_WR_COMMIT});
            } else {
                bk.next_pre = std::max(bk.next_pre, cycle_ + T_RTP);
                mem_.next_rd_any = std::max(mem_.next_rd_any, cycle_ + T_CCD_S);
                mem_.next_rd_bg[bg] = std::max(mem_.next_rd_bg[bg], cycle_ + T_CCD_L);
                mem_.next_wr_any = std::max(mem_.next_wr_any, cycle_ + T_RTW);
                uint32_t word = dram_[beat_p];
                for (const auto& wp : mem_.wr_pipe) {
                    if (wp.valid && wp.addr_p == beat_p) {
                        word = merge_bytes(word, wp.data, wp.mask);
                    }
                }
                mem_.rd_pipe.push_back(ReadPipeEntry{true, e.source, beat, word, cycle_ + T_RD_LAT});
            }

            if (e.is_burst) {
                e.beat_idx++;
                if (e.beat_idx >= 4) {
                    e.valid = false;
                    e.reusable_cycle = cycle_ + 2;
                    mem_.burst_owner = -1;
                } else {
                    mem_.burst_owner = idx;
                }
            } else {
                e.valid = false;
                e.reusable_cycle = cycle_ + 2;
            }
            cmd_issued = true;
        };

        // Check per-bank OLDEST starving request (age >= STARVE_AGE) and per-command-class reservation
        std::array<bool, 4> bank_starving{false, false, false, false};
        std::array<uint64_t, 4> bank_starve_seq{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
        std::array<uint16_t, 4> bank_starve_row{0, 0, 0, 0};
        uint64_t starv_col_seq = UINT64_MAX;
        bool starv_col_is_write = false;
        bool starv_needs_act = false;
        for (int i = 0; i < 8; ++i) {
            const auto& e = mem_.queue[i];
            if (!e.valid) continue;
            if (e.age >= STARVE_AGE) {
                uint8_t b = p_bank(e.addr_p);
                uint16_t row = p_row(e.addr_p);
                if (!bank_starving[b] || e.seq < bank_starve_seq[b]) {
                    bank_starving[b] = true;
                    bank_starve_seq[b] = e.seq;
                    bank_starve_row[b] = row;
                }
            }
        }
        for (int i = 0; i < 8; ++i) {
            const auto& e = mem_.queue[i];
            if (!e.valid || e.age < STARVE_AGE) continue;
            uint8_t b = p_bank(e.addr_p);
            uint16_t row = p_row(e.addr_p);
            if (bank_blocked_by_forced_vic(b)) continue;
            if (row != bank_starve_row[b]) continue;
            const auto& bk = mem_.banks[b];
            if (bk.open && bk.open_row == row) {
                if (e.seq < starv_col_seq) {
                    starv_col_seq = e.seq;
                    starv_col_is_write = e.is_write;
                }
            } else if (!bk.open) {
                starv_needs_act = true;
            }
        }

        // --- Priority 3: Soft Periodic Per-Bank Refresh (REFpb) ---
        if (!cmd_issued && mem_.ref_debt > 0 && !mem_.ref_drain) {
            for (int k = 0; k < 4; ++k) {
                uint8_t b = static_cast<uint8_t>((mem_.ref_bank_cur + k) & 3u);
                auto& bk = mem_.banks[b];
                if (!bk.open && cycle_ >= bk.next_ref) {
                    bk.next_act = std::max(bk.next_act, cycle_ + T_RFC_PB);
                    bk.next_ref = std::max(bk.next_ref, cycle_ + T_RFC_PB);
                    on_bank_refresh(b, false);
                    mem_.ref_bank_cur = static_cast<uint8_t>((b + 1u) & 3u);
                    mem_.ref_pb_cnt++;
                    if (mem_.ref_pb_cnt >= 4) {
                        mem_.ref_pb_cnt = 0;
                        if (mem_.ref_debt > 0) mem_.ref_debt--;
                    }
                    cmd_issued = true;
                    break;
                }
            }
        }

        // --- Priority 4: Soft TRR (victim queue) / Soft RAA RFM on closed ready non-starving bank ---
        if (!cmd_issued && mem_.vic_count > 0) {
            for (int k = 0; k < 4 && !cmd_issued; ++k) {
                uint8_t target_b = static_cast<uint8_t>((mem_.ref_bank_cur + k) & 3u);
                for (uint8_t i = 0; i < mem_.vic_count; ++i) {
                    uint8_t idx = (mem_.vic_head + i) & 3u;
                    auto& vic = mem_.victims[idx];
                    if (!vic.valid || vic.bank != target_b) continue;
                    auto& bk = mem_.banks[vic.bank];
                    if (!bk.open && cycle_ >= bk.next_ref && !bank_starving[vic.bank]) {
                        uint32_t lat = vic.double_sided ? T_RFM_DS : T_RFM_SOFT;
                        bk.next_act = std::max(bk.next_act, cycle_ + lat);
                        bk.next_ref = std::max(bk.next_ref, cycle_ + lat);
                        bk.raa = (bk.raa >= RAA_RFM_DEC) ? static_cast<uint8_t>(bk.raa - RAA_RFM_DEC) : 0;
                        mem_.ref_bank_cur = static_cast<uint8_t>((vic.bank + 1u) & 3u);
                        for (int h = 0; h < 4; ++h) {
                            if (bk.hot[h].valid && bk.hot[h].row == vic.agg_row) {
                                bk.hot[h].count >>= 1;
                                if (bk.hot[h].count == 0) bk.hot[h].valid = false;
                            }
                        }
                        vic.valid = false;
                        std::array<VictimEntry, 4> tmp{};
                        uint8_t nc = 0;
                        for (uint8_t j = 0; j < mem_.vic_count; ++j) {
                            auto e = mem_.victims[(mem_.vic_head + j) & 3u];
                            if (e.valid) tmp[nc++] = e;
                        }
                        mem_.victims = tmp;
                        mem_.vic_head = 0;
                        mem_.vic_count = nc;
                        cmd_issued = true;
                        break;
                    }
                }
            }
        }
        if (!cmd_issued) {
            for (int k = 0; k < 4; ++k) {
                uint8_t b = static_cast<uint8_t>((mem_.ref_bank_cur + k) & 3u);
                auto& bk = mem_.banks[b];
                if (bk.raa >= RAA_SOFT_TH && !bk.open && cycle_ >= bk.next_ref && !bank_starving[b]) {
                    bk.next_act = std::max(bk.next_act, cycle_ + T_RFM_SOFT);
                    bk.next_ref = std::max(bk.next_ref, cycle_ + T_RFM_SOFT);
                    bk.raa = (bk.raa >= RAA_RFM_DEC) ? static_cast<uint8_t>(bk.raa - RAA_RFM_DEC) : 0;
                    mem_.ref_bank_cur = static_cast<uint8_t>((b + 1u) & 3u);
                    cmd_issued = true;
                    break;
                }
            }
        }

        // --- Priority 5: Normal Queue Scheduling (Single Burst Owner -> FR-FCFS + Starvation + Write-Drain) ---
        if (!cmd_issued && mem_.burst_owner >= 0) {
            if (can_issue_col(mem_.burst_owner)) {
                issue_col(mem_.burst_owner);
            }
        }

        // 5b. Pick best eligible command: column (RD/WR), ACT, or PRE!
        if (!cmd_issued) {
            std::array<bool, 4> bank_has_hit{false, false, false, false};
            for (int i = 0; i < 8; ++i) {
                const auto& e = mem_.queue[i];
                if (!e.valid) continue;
                uint8_t b = p_bank(e.addr_p);
                if (mem_.banks[b].open && mem_.banks[b].open_row == p_row(e.addr_p)) {
                    if (!bank_starving[b] || p_row(e.addr_p) == bank_starve_row[b]) {
                        bank_has_hit[b] = true;
                    }
                }
            }

            enum CmdType { CMD_NONE, CMD_COL, CMD_ACT, CMD_PRE };
            struct Candidate {
                CmdType type = CMD_NONE;
                int qidx = -1;
                uint8_t bank = 0;
                uint16_t row = 0;
                bool starving = false;
                bool pref_dir = false;
                uint64_t seq = 0;
            };
            Candidate best{};

            auto better = [&](const Candidate& a, const Candidate& b) -> bool {
                if (b.type == CMD_NONE) return true;
                auto rank = [](CmdType t) { return t == CMD_COL ? 3 : (t == CMD_ACT ? 2 : 1); };
                if (a.starving != b.starving) return a.starving;
                if (rank(a.type) != rank(b.type)) return rank(a.type) > rank(b.type);
                if (a.starving && b.starving) return a.seq < b.seq;
                if (a.type != CMD_PRE && a.pref_dir != b.pref_dir) return a.pref_dir;
                return a.seq < b.seq;
            };

            for (int i = 0; i < 8; ++i) {
                const auto& e = mem_.queue[i];
                if (!e.valid) continue;
                uint8_t b = p_bank(e.addr_p);
                uint16_t row = p_row(e.addr_p);
                if (bank_blocked_by_forced_vic(b)) continue;

                const auto& bk = mem_.banks[b];
                bool is_starv = (e.age >= STARVE_AGE);
                bool pref = mem_.write_drain ? e.is_write : !e.is_write;

                if (bk.open && bk.open_row == row) {
                    if (mem_.burst_owner < 0 && can_issue_col(i)) {
                        if ((starv_col_seq == UINT64_MAX || (is_starv && e.is_write == starv_col_is_write)) && (!bank_starving[b] || row == bank_starve_row[b])) {
                            Candidate cand{CMD_COL, i, b, row, is_starv, pref, e.seq};
                            if (better(cand, best)) best = cand;
                        }
                    }
                } else if (!bk.open) {
                    if (cycle_ >= bk.next_act && can_act_global(b)) {
                        if ((!starv_needs_act || is_starv) && (!bank_starving[b] || row == bank_starve_row[b])) {
                            Candidate cand{CMD_ACT, i, b, row, is_starv, pref, e.seq};
                            if (better(cand, best)) best = cand;
                        }
                    }
                } else {
                    if ((!bank_has_hit[b] || (bank_starving[b] && row == bank_starve_row[b])) && cycle_ >= bk.next_pre) {
                        Candidate cand{CMD_PRE, i, b, row, is_starv, pref, e.seq};
                        if (better(cand, best)) best = cand;
                    }
                }
            }

            if (best.type == CMD_COL) {
                issue_col(best.qidx);
            } else if (best.type == CMD_ACT) {
                record_act(best.bank, best.row);
                cmd_issued = true;
            } else if (best.type == CMD_PRE) {
                record_pre(best.bank);
                cmd_issued = true;
            }
        }

        // --- Priority 6: Open-row idle timer automatic precharge ---
        if (!cmd_issued) {
            for (uint8_t b = 0; b < 4; ++b) {
                auto& bk = mem_.banks[b];
                if (bk.open && bk.open_idle >= T_OPEN_IDLE && cycle_ >= bk.next_pre) {
                    // Check no queued row-hit waiting for this bank
                    bool has_row_req = false;
                    for (int i = 0; i < 8; ++i) {
                        if (mem_.queue[i].valid && p_bank(mem_.queue[i].addr_p) == b && p_row(mem_.queue[i].addr_p) == bk.open_row) {
                            has_row_req = true;
                            break;
                        }
                    }
                    if (!has_row_req) {
                        record_pre(b);
                        cmd_issued = true;
                        break;
                    }
                }
            }
        }
    }

end_of_cycle_updates:
    // Increment open-row idle timers (6-bit saturating)
    for (int b = 0; b < 4; ++b) {
        auto& bk = mem_.banks[b];
        if (bk.open) {
            if (bk.open_idle < 63) bk.open_idle++;
        } else {
            bk.open_idle = 0;
        }
    }

    // Increment 7-bit saturating age of queued transactions
    for (int i = 0; i < 8; ++i) {
        if (mem_.queue[i].valid && mem_.queue[i].age < 127) {
            mem_.queue[i].age++;
        }
    }

    // Channel idle counter -> Precharge Power-Down (PPD)
    // Re-check post-command idle status
    bool post_all_idle = (q_count == 0) && !mem_.ref_drain && !has_forced_vic && (mem_.ref_debt == 0) && (mem_.vic_count == 0) && !mem_.ppd && (cycle_ >= mem_.wake_until);
    if (post_all_idle) {
        for (int b = 0; b < 4; ++b) {
            if (mem_.banks[b].open || mem_.banks[b].next_act > cycle_ || mem_.banks[b].next_ref > cycle_) {
                post_all_idle = false;
                break;
            }
        }
    }
    if (post_all_idle) {
        if (mem_.chan_idle < 63) mem_.chan_idle++;
        if (mem_.chan_idle >= T_CHAN_IDLE) {
            mem_.ppd = true;
            mem_.chan_idle = 0;
        }
    } else if (!mem_.ppd) {
        mem_.chan_idle = 0;
    }
}

bool SimDevice::is_system_drained() const {
    if (!cores_[0].halted || !cores_[1].halted) return false;
    for (int i = 0; i < 2; ++i) {
        if (cores_[i].retire.valid) return false;
        if (cores_[i].sf_count > 0 || cores_[i].held_store_valid) return false;
        if (cores_[i].read_in_flight || cores_[i].cached_wr_resp_pending) return false;
    }
    if (cache_.ports[0].valid || cache_.ports[1].valid) return false;
    if (cache_.refill.active || cache_.wb_buf.valid) return false;
    if (cache_.p2_rd_valid || cache_.p2_wb_fill > 0) return false;
    for (int i = 0; i < 8; ++i) {
        if (mem_.queue[i].valid) return false;
    }
    if (!mem_.rd_pipe.empty() || !mem_.wr_pipe.empty()) return false;
    return true;
}

void SimDevice::step_cycle() {
    cycle_++;

    // 1. Deliver DRAM read/write pipeline completions due on this cycle
    deliver_mem_responses();

    // 2. Step shared data cache start-of-cycle (WB streaming, registered hits, refill install)
    step_cache_start_of_cycle();

    // 3. Step both cores (retire, fetch, execute, form single data port offers)
    bool was_exec_0 = cores_[0].exec.active;
    bool was_exec_1 = cores_[1].exec.active;
    std::array<DataOffer, 2> direct_offers{};
    std::array<DataOffer, 2> cache_offers{};
    step_core_stage1_retire_fetch_exec(cores_[0], direct_offers[0], cache_offers[0]);
    if (done_) return;
    step_core_stage1_retire_fetch_exec(cores_[1], direct_offers[1], cache_offers[1]);
    if (done_) return;

    // 4. Cache port admission & same-cycle tag lookup / refill launch
    accept_cache_offers(cache_offers);
    step_cache_lookup_and_refill();

    // 5. Memory controller admission (Port 0, Port 1, Port 2)
    step_mem_admit(direct_offers);

    // 5b. Complete fence / fence.i if store FIFO just became empty on this cycle
    step_core_post_admit_fence(cores_[0], was_exec_0);
    step_core_post_admit_fence(cores_[1], was_exec_1);

    // 6. Memory controller scheduler & DRAM rank
    step_mem_scheduler();

    // 7. Check completion & horizon
    if (is_system_drained()) {
        done_ = true;
        return;
    }
    if (cycle_ >= MAX_CYCLES) {
        timeout_ = true;
        done_ = true;
    }
}

void SimDevice::run() {
    done_ = false;
    timeout_ = false;
    while (!done_) {
        step_cycle();
    }
}

} // namespace sim
