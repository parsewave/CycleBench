#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

namespace sim {

constexpr uint32_t MAX_CYCLES = 200000;
constexpr uint32_t MAX_RETIRED = 8192;
constexpr uint32_t CKPT_INTERVAL = 256;
constexpr uint32_t IMEM_WORDS = 4096;
constexpr uint32_t DRAM_WORDS = 131072; // 4 banks * 512 rows * 64 cols

// DRAM timing parameters
constexpr int T_RCD = 6;
constexpr int T_RP = 6;
constexpr int T_RAS = 14;
constexpr int T_RC = 20;
constexpr int T_RTP = 4;
constexpr int T_WR_PRE = 11;   // WR -> PRE
constexpr int T_RRD_S = 3;
constexpr int T_RRD_L = 5;
constexpr int T_CCD_S = 2;
constexpr int T_CCD_L = 4;
constexpr int T_FAW = 28;
constexpr int T_RTW = 6;
constexpr int T_WTR_S = 7;
constexpr int T_WTR_L = 10;
constexpr int T_RL = 5;        // RD -> data return to port
constexpr int T_WL = 3;        // WR -> data commit to DRAM array
constexpr int T_XP = 6;        // Power-down wake latency
constexpr int T_AUTOPRE = 13;  // Open-row idle timer
constexpr int T_PD_IDLE = 11;  // Closed-channel idle timer
constexpr int T_REFI = 140;    // Periodic refresh interval
constexpr int T_RFC_PB = 16;   // Per-bank refresh latency
constexpr int T_RFC_AB = 28;   // All-bank refresh latency
constexpr int T_TRR_S = 14;    // Single-sided / RAA targeted refresh latency
constexpr int T_TRR_D = 22;    // Double-sided targeted refresh latency

constexpr int AGE_STARVE = 28;
constexpr int WDRAIN_HIGH = 5;
constexpr int WDRAIN_LOW = 1;

constexpr int RAA_THRESH = 20;
constexpr int RAA_REF_DEC = 2;
constexpr int RAA_MIT_DEC = 12;
constexpr int HOT_THRESH = 8;
constexpr int HOT_DBL_NEIGHBOR = 4;

inline uint32_t crc32_word(uint32_t crc, uint32_t w) {
    for (int i = 0; i < 4; ++i) {
        crc ^= (w >> (8 * i)) & 0xffu;
        for (int b = 0; b < 8; ++b) {
            if (crc & 1u)
                crc = (crc >> 1) ^ 0xedb88320u;
            else
                crc >>= 1;
        }
    }
    return crc;
}

inline int32_t sext(uint32_t v, int bits) {
    uint32_t m = 1u << (bits - 1);
    return static_cast<int32_t>((v ^ m) - m);
}

inline int bit_length_u32(uint32_t v) {
    if (v == 0) return 0;
    return 32 - __builtin_clz(v);
}

struct DecodedInst {
    bool valid = false;
    bool is_ebreak = false;
    bool is_fence = false;
    bool is_fence_i = false;
    bool is_cond_br = false;
    bool is_jal = false;
    bool is_jalr = false;
    bool is_load = false;
    bool is_store = false;
    bool is_mul = false;
    bool is_div = false;
    uint32_t expanded = 0;
    uint8_t opcode = 0;
    uint8_t rd = 0;
    uint8_t rs1 = 0;
    uint8_t rs2 = 0;
    uint8_t funct3 = 0;
    uint8_t funct7 = 0;
    int32_t imm = 0;
};

inline uint32_t encode_itype(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (static_cast<uint32_t>(imm) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
inline uint32_t encode_stype(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t op) {
    uint32_t u = static_cast<uint32_t>(imm);
    return ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((u & 31u) << 7) | op;
}
inline uint32_t encode_rtype(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
inline uint32_t encode_btype(int32_t d, uint32_t rs2, uint32_t rs1, uint32_t f3) {
    uint32_t u = static_cast<uint32_t>(d);
    return ((u & 4096u) << 19) | ((u & 2016u) << 20) | (rs2 << 20) | (rs1 << 15) |
           (f3 << 12) | ((u & 30u) << 7) | ((u & 2048u) >> 4) | 0x63u;
}
inline uint32_t encode_jtype(int32_t d, uint32_t rd) {
    uint32_t u = static_cast<uint32_t>(d);
    return ((u & 0x100000u) << 11) | ((u & 2046u) << 20) | ((u & 2048u) << 9) |
           (u & 0xff000u) | (rd << 7) | 0x6fu;
}

inline bool expand_compact(uint16_t h, uint32_t& out) {
    uint32_t quad = h & 3u;
    uint32_t f3 = (h >> 13) & 7u;
    if (quad == 0) {
        if (f3 == 2 || f3 == 6) {
            uint32_t rd_rs2 = 8u + ((h >> 2) & 7u);
            uint32_t rs1 = 8u + ((h >> 7) & 7u);
            int32_t off = static_cast<int32_t>((((h >> 5) & 1u) << 6) | (((h >> 10) & 7u) << 3) | (((h >> 6) & 1u) << 2));
            if (f3 == 2) out = encode_itype(off, rs1, 2, rd_rs2, 0x03);
            else         out = encode_stype(off, rd_rs2, rs1, 2, 0x23);
            return true;
        }
        return false;
    } else if (quad == 1) {
        if (f3 == 0) {
            // c.nop / c.addi
            uint32_t rd = (h >> 7) & 31u;
            int32_t imm = sext((((h >> 12) & 1u) << 5) | ((h >> 2) & 31u), 6);
            if (rd == 0 || imm == 0) out = 0x00000013u;
            else out = encode_itype(imm, rd, 0, rd, 0x13);
            return true;
        } else if (f3 == 2) {
            // c.li
            uint32_t rd = (h >> 7) & 31u;
            int32_t imm = sext((((h >> 12) & 1u) << 5) | ((h >> 2) & 31u), 6);
            if (rd == 0) out = 0x00000013u;
            else out = encode_itype(imm, 0, 0, rd, 0x13);
            return true;
        } else if (f3 == 5) {
            // c.j
            uint32_t d = (((h >> 12) & 1u) << 11) |
                         (((h >> 11) & 1u) << 4)  |
                         (((h >> 9) & 3u) << 8)   |
                         (((h >> 8) & 1u) << 10)  |
                         (((h >> 7) & 1u) << 6)   |
                         (((h >> 6) & 1u) << 7)   |
                         (((h >> 3) & 7u) << 1)   |
                         (((h >> 2) & 1u) << 5);
            out = encode_jtype(sext(d, 12), 0);
            return true;
        } else if (f3 == 6 || f3 == 7) {
            // c.beqz / c.bnez
            uint32_t rs1 = 8u + ((h >> 7) & 7u);
            uint32_t d = (((h >> 12) & 1u) << 8) |
                         (((h >> 10) & 3u) << 3) |
                         (((h >> 5) & 3u) << 6)  |
                         (((h >> 3) & 3u) << 1)  |
                         (((h >> 2) & 1u) << 5);
            out = encode_btype(sext(d, 9), 0, rs1, (f3 == 6) ? 0u : 1u);
            return true;
        }
        return false;
    } else if (quad == 2) {
        if (f3 == 4) {
            uint32_t bit12 = (h >> 12) & 1u;
            uint32_t rd = (h >> 7) & 31u;
            uint32_t rs2 = (h >> 2) & 31u;
            if (rs2 == 0) return false; // reserved (c.jr/c.jalr/c.ebreak not in ISA)
            if (rd == 0) out = 0x00000013u;
            else if (bit12 == 0) out = encode_rtype(0, rs2, 0, 0, rd, 0x33);
            else out = encode_rtype(0, rs2, rd, 0, rd, 0x33);
            return true;
        }
        return false;
    }
    return false;
}

inline DecodedInst decode_32(uint32_t inst) {
    DecodedInst d;
    d.expanded = inst;
    d.opcode = inst & 0x7fu;
    d.rd = (inst >> 7) & 31u;
    d.funct3 = (inst >> 12) & 7u;
    d.rs1 = (inst >> 15) & 31u;
    d.rs2 = (inst >> 20) & 31u;
    d.funct7 = (inst >> 25) & 0x7fu;

    switch (d.opcode) {
        case 0x37: // lui
        case 0x17: // auipc
            d.imm = static_cast<int32_t>(inst & 0xfffff000u);
            d.valid = true;
            break;
        case 0x6f: { // jal
            uint32_t u = (((inst >> 31) & 1u) << 20) |
                         (((inst >> 21) & 0x3ffu) << 1) |
                         (((inst >> 20) & 1u) << 11) |
                         (inst & 0xff000u);
            d.imm = sext(u, 21);
            d.is_jal = true;
            d.valid = true;
            break;
        }
        case 0x67: // jalr
            if (d.funct3 == 0) {
                d.imm = sext(inst >> 20, 12);
                d.is_jalr = true;
                d.valid = true;
            }
            break;
        case 0x63: // branches
            if (d.funct3 == 0 || d.funct3 == 1 || d.funct3 == 4 || d.funct3 == 5 || d.funct3 == 6 || d.funct3 == 7) {
                uint32_t u = (((inst >> 31) & 1u) << 12) |
                             (((inst >> 25) & 0x3fu) << 5) |
                             (((inst >> 8) & 0xfu) << 1) |
                             (((inst >> 7) & 1u) << 11);
                d.imm = sext(u, 13);
                d.is_cond_br = true;
                d.valid = true;
            }
            break;
        case 0x03: // loads
            if (d.funct3 == 0 || d.funct3 == 1 || d.funct3 == 2 || d.funct3 == 4 || d.funct3 == 5) {
                d.imm = sext(inst >> 20, 12);
                d.is_load = true;
                d.valid = true;
            }
            break;
        case 0x23: // stores
            if (d.funct3 == 0 || d.funct3 == 1 || d.funct3 == 2) {
                uint32_t u = ((inst >> 25) << 5) | ((inst >> 7) & 31u);
                d.imm = sext(u, 12);
                d.is_store = true;
                d.valid = true;
            }
            break;
        case 0x13: // OP-IMM
            if (d.funct3 == 1) {
                if (d.funct7 == 0) {
                    d.imm = static_cast<int32_t>(d.rs2);
                    d.valid = true;
                }
            } else if (d.funct3 == 5) {
                if (d.funct7 == 0 || d.funct7 == 0x20) {
                    d.imm = static_cast<int32_t>(d.rs2);
                    d.valid = true;
                }
            } else {
                d.imm = sext(inst >> 20, 12);
                d.valid = true;
            }
            break;
        case 0x33: // OP
            if (d.funct7 == 0) {
                d.valid = true;
            } else if (d.funct7 == 0x20) {
                if (d.funct3 == 0 || d.funct3 == 5) d.valid = true;
            } else if (d.funct7 == 0x01) {
                if (d.funct3 < 4) d.is_mul = true;
                else d.is_div = true;
                d.valid = true;
            }
            break;
        case 0x0f: // fence / fence.i
            if (inst == 0x0ff0000fu || (d.funct3 == 0 && d.rd == 0 && d.rs1 == 0)) {
                d.is_fence = true;
                d.valid = true;
            } else if (inst == 0x0000100fu || (d.funct3 == 1 && d.rd == 0 && d.rs1 == 0 && (inst >> 20) == 0)) {
                d.is_fence_i = true;
                d.valid = true;
            }
            break;
        case 0x73:
            if (inst == 0x00100073u) {
                d.is_ebreak = true;
                d.valid = true;
            }
            break;
        default:
            break;
    }
    return d;
}

struct CheckpointRecord {
    uint32_t id;
    uint32_t delta;
    uint32_t crc;
};

// ============================================================
// Memory Controller & Banked DRAM
// ============================================================
struct DramReq {
    uint8_t src = 0;        // 0=C0 direct, 1=C1 direct, 2=Cache
    uint32_t paddr = 0;     // physical word address (17-bit)
    bool is_write = false;
    bool is_burst = false;  // false=1 word (direct), true=4 words (cache line)
    uint8_t mask = 0xf;     // byte enable for 1-word direct write
    uint32_t data[4] = {};
    uint8_t age = 0;        // 7-bit saturating (0..127)
    uint8_t beat = 0;       // 0..3
    uint64_t seq = 0;       // admission sequence number for ordering
};

struct ReadPipeEntry {
    int delay = 0;
    uint8_t src = 0;
    uint32_t paddr = 0;
    uint8_t beat = 0;
    bool is_burst = false;
    uint32_t data = 0;
};

struct WritePipeEntry {
    int delay = 0;
    uint32_t paddr = 0;
    uint8_t mask = 0xf;
    uint32_t data = 0;
};

struct HotRowEntry {
    bool valid = false;
    uint16_t row = 0;
    uint8_t count = 0; // 7-bit saturating (0..127)
};

struct VictimEntry {
    uint8_t bank = 0;
    uint16_t row = 0;
    bool double_sided = false;
};

struct BankState {
    bool open = false;
    uint16_t open_row = 0;
    int t_rcd = 0;     // ACT -> RD/WR
    int t_ras = 0;     // ACT -> PRE
    int t_rc = 0;      // ACT -> ACT
    int t_rp = 0;      // PRE -> ACT/REF
    int t_rtp = 0;     // RD -> PRE
    int t_wr = 0;      // WR -> PRE
    int t_rfc = 0;     // REF/TRR -> ACT/REF
    int idle_open = 0; // 6-bit open-row idle timer
    uint8_t raa = 0;   // 6-bit RAA counter (0..63)
    HotRowEntry hot[4];
};

struct DramResp {
    bool valid = false;
    uint8_t src = 0;
    uint8_t beat = 0;
    bool is_burst = false;
    uint32_t data = 0;
};

class DramController {
public:
    std::array<uint32_t, DRAM_WORDS> mem{};

    BankState bank[4];
    int t_rrd_grp[2] = {0, 0};
    int t_rrd_all = 0;
    int t_ccd_grp[2] = {0, 0};
    int t_ccd_all = 0;
    int t_rtw = 0;
    int t_wtr_grp[2] = {0, 0};
    int t_wtr_all = 0;
    int faw_hist[4] = {0, 0, 0, 0}; // remaining cycles until each of last 4 ACTs leaves FAW window

    // Power-down
    int ch_idle = 0;
    bool in_pd = false;
    int wake_cnt = 0;

    // Refresh
    int refi_timer = 0;
    uint8_t ref_debt = 0; // 3-bit (0..7)
    bool drain_latch = false;
    uint8_t ref_cursor = 0; // 2-bit (0..3)
    uint8_t pb_round = 0;   // 2-bit (0..3)

    // Rowhammer victim queue (4 entries)
    std::deque<VictimEntry> victim_q;

    // Transaction queue (8 entries)
    std::vector<DramReq> queue;
    uint8_t admit_ptr = 0;
    uint64_t next_seq = 1;
    bool write_drain = false;
    int burst_owner_idx = -1; // index into queue, or -1 if none (tracked by seq!)
    uint64_t burst_owner_seq = 0;

    // Port 2 write-back staging buffer
    uint32_t wb_stage_addr = 0; // line-aligned paddr
    uint32_t wb_stage_data[4] = {};
    int wb_stage_count = 0;

    // Pipelines
    std::vector<ReadPipeEntry> rd_pipe;
    std::vector<WritePipeEntry> wr_pipe;

    // Outputs delivered this cycle
    DramResp resp_port[3];

    void reset(bool zero_mem = true) {
        if (zero_mem) mem.fill(0);
        for (int b = 0; b < 4; ++b) {
            bank[b] = BankState{};
        }
        t_rrd_grp[0] = t_rrd_grp[1] = 0;
        t_rrd_all = 0;
        t_ccd_grp[0] = t_ccd_grp[1] = 0;
        t_ccd_all = 0;
        t_rtw = 0;
        t_wtr_grp[0] = t_wtr_grp[1] = 0;
        t_wtr_all = 0;
        for (int i = 0; i < 4; ++i) faw_hist[i] = 0;
        ch_idle = 0;
        in_pd = false;
        wake_cnt = 0;
        refi_timer = 0;
        ref_debt = 0;
        drain_latch = false;
        ref_cursor = 0;
        pb_round = 0;
        victim_q.clear();
        queue.clear();
        admit_ptr = 0;
        next_seq = 1;
        write_drain = false;
        burst_owner_seq = 0;
        wb_stage_addr = 0;
        wb_stage_count = 0;
        rd_pipe.clear();
        wr_pipe.clear();
        for (int p = 0; p < 3; ++p) resp_port[p] = DramResp{};
    }

    static inline uint8_t bank_of(uint32_t p) { return (p >> 6) & 3u; }
    static inline uint16_t row_of(uint32_t p) { return (p >> 8) & 0x1ffu; }
    static inline uint8_t group_of(uint8_t b) { return (b >> 1) & 1u; }
    static inline uint32_t line_of(uint32_t p) { return p >> 2; }

    bool is_idle_for_done() const {
        return queue.empty() && wb_stage_count == 0 && rd_pipe.empty() && wr_pipe.empty();
    }

    int free_slots() const { return 8 - static_cast<int>(queue.size()); }

    // Commit data from write pipeline / deliver from read pipeline at start of cycle
    void step_pipelines() {
        for (int p = 0; p < 3; ++p) resp_port[p] = DramResp{};

        for (auto it = wr_pipe.begin(); it != wr_pipe.end(); ) {
            it->delay--;
            if (it->delay <= 0) {
                uint32_t cur = mem[it->paddr];
                uint32_t val = it->data;
                uint32_t next = cur;
                for (int lane = 0; lane < 4; ++lane) {
                    if (it->mask & (1u << lane)) {
                        uint32_t m = 0xffu << (8 * lane);
                        next = (next & ~m) | (val & m);
                    }
                }
                mem[it->paddr] = next;
                it = wr_pipe.erase(it);
            } else {
                ++it;
            }
        }

        for (auto it = rd_pipe.begin(); it != rd_pipe.end(); ) {
            it->delay--;
            if (it->delay <= 0) {
                resp_port[it->src] = DramResp{true, it->src, it->beat, it->is_burst, it->data};
                it = rd_pipe.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool has_older_same_line(size_t idx) const {
        uint32_t ln = line_of(queue[idx].paddr);
        uint64_t seq = queue[idx].seq;
        for (size_t i = 0; i < queue.size(); ++i) {
            if (i != idx && queue[i].seq < seq && line_of(queue[i].paddr) == ln) {
                return true;
            }
        }
        return false;
    }

    bool can_act(uint8_t b) const {
        const auto& bk = bank[b];
        uint8_t g = group_of(b);
        if (bk.open || bk.t_rp > 0 || bk.t_rc > 0 || bk.t_rfc > 0) return false;
        if (t_rrd_all > 0 || t_rrd_grp[g] > 0) return false;
        if (faw_hist[0] > 0) return false;
        return true;
    }

    bool can_pre(uint8_t b) const {
        const auto& bk = bank[b];
        if (!bk.open) return false;
        if (bk.t_ras > 0 || bk.t_rtp > 0 || bk.t_wr > 0) return false;
        return true;
    }

    bool can_rd(uint8_t b, uint16_t row) const {
        const auto& bk = bank[b];
        uint8_t g = group_of(b);
        if (!bk.open || bk.open_row != row) return false;
        if (bk.t_rcd > 0 || bk.t_rfc > 0) return false;
        if (t_ccd_all > 0 || t_ccd_grp[g] > 0) return false;
        if (t_wtr_all > 0 || t_wtr_grp[g] > 0) return false;
        return true;
    }

    bool can_wr(uint8_t b, uint16_t row) const {
        const auto& bk = bank[b];
        uint8_t g = group_of(b);
        if (!bk.open || bk.open_row != row) return false;
        if (bk.t_rcd > 0 || bk.t_rfc > 0) return false;
        if (t_ccd_all > 0 || t_ccd_grp[g] > 0) return false;
        if (t_rtw > 0) return false;
        return true;
    }

    bool can_ref_pb(uint8_t b) const {
        const auto& bk = bank[b];
        return !bk.open && bk.t_rp == 0 && bk.t_rfc == 0;
    }

    bool can_ref_ab() const {
        for (int b = 0; b < 4; ++b) {
            if (bank[b].open || bank[b].t_rp > 0 || bank[b].t_rfc > 0) return false;
        }
        return true;
    }

    void push_victim(uint8_t b, uint16_t row, bool dbl) {
        for (auto& v : victim_q) {
            if (v.bank == b && v.row == row) return;
        }
        if (victim_q.size() < 4) {
            victim_q.push_back(VictimEntry{b, row, dbl});
        } else if (dbl) {
            // Upgrade or replace oldest non-double-sided
            for (auto& v : victim_q) {
                if (!v.double_sided) {
                    v = VictimEntry{b, row, true};
                    return;
                }
            }
        }
    }

    void on_activate_rh(uint8_t b, uint16_t row) {
        auto& bk = bank[b];
        if (bk.raa < 63) bk.raa++;

        // Update 4-entry Misra-Gries hot-row table
        int hit_idx = -1;
        int empty_idx = -1;
        for (int i = 0; i < 4; ++i) {
            if (bk.hot[i].valid && bk.hot[i].row == row) {
                hit_idx = i;
                break;
            }
            if ((!bk.hot[i].valid || bk.hot[i].count == 0) && empty_idx < 0) {
                empty_idx = i;
            }
        }
        uint8_t new_cnt = 0;
        if (hit_idx >= 0) {
            if (bk.hot[hit_idx].count < 127) bk.hot[hit_idx].count++;
            new_cnt = bk.hot[hit_idx].count;
        } else if (empty_idx >= 0) {
            bk.hot[empty_idx] = HotRowEntry{true, row, 1};
            new_cnt = 1;
        } else {
            // Full-table miss decrements all counts
            for (int i = 0; i < 4; ++i) {
                if (bk.hot[i].count > 0) bk.hot[i].count--;
                if (bk.hot[i].count == 0) bk.hot[i].valid = false;
            }
            new_cnt = 0;
        }

        if (new_cnt >= HOT_THRESH) {
            uint16_t r_minus2 = (row + 510u) & 0x1ffu;
            uint16_t r_plus2 = (row + 2u) & 0x1ffu;
            bool dbl = false;
            for (int i = 0; i < 4; ++i) {
                if (bk.hot[i].valid && (bk.hot[i].row == r_minus2 || bk.hot[i].row == r_plus2) &&
                    bk.hot[i].count >= HOT_DBL_NEIGHBOR) {
                    dbl = true;
                    break;
                }
            }
            push_victim(b, row, dbl);
        }
    }

    void on_refresh_rh(uint8_t b, bool is_all_bank) {
        auto& bk = bank[b];
        bk.raa = (bk.raa > RAA_REF_DEC) ? (bk.raa - RAA_REF_DEC) : 0;
        if (is_all_bank) {
            for (int i = 0; i < 4; ++i) {
                if (bk.hot[i].valid && bk.hot[i].count > 0) {
                    bk.hot[i].count >>= 1;
                    if (bk.hot[i].count == 0) bk.hot[i].valid = false;
                }
            }
        }
    }

    void on_trr_rh(uint8_t b, int hot_row_opt, bool /*is_raa*/) {
        auto& bk = bank[b];
        bk.raa = (bk.raa > RAA_MIT_DEC) ? (bk.raa - RAA_MIT_DEC) : 0;
        if (hot_row_opt >= 0) {
            for (int i = 0; i < 4; ++i) {
                if (bk.hot[i].valid && bk.hot[i].row == static_cast<uint16_t>(hot_row_opt)) {
                    bk.hot[i].count >>= 1;
                    if (bk.hot[i].count == 0) bk.hot[i].valid = false;
                }
            }
        }
    }

    void issue_act(uint8_t b, uint16_t row) {
        auto& bk = bank[b];
        uint8_t g = group_of(b);
        bk.open = true;
        bk.open_row = row;
        bk.t_rcd = T_RCD;
        bk.t_ras = T_RAS;
        bk.t_rc = T_RC;
        bk.idle_open = 0;
        t_rrd_all = std::max(t_rrd_all, T_RRD_S);
        t_rrd_grp[g] = std::max(t_rrd_grp[g], T_RRD_L);
        faw_hist[0] = faw_hist[1];
        faw_hist[1] = faw_hist[2];
        faw_hist[2] = faw_hist[3];
        faw_hist[3] = T_FAW;
        on_activate_rh(b, row);
    }

    void issue_pre(uint8_t b) {
        auto& bk = bank[b];
        bk.open = false;
        bk.t_rp = T_RP;
        bk.idle_open = 0;
    }

    void issue_rd(size_t idx) {
        auto& req = queue[idx];
        uint32_t word_p = req.is_burst ? ((req.paddr & ~3u) | req.beat) : req.paddr;
        uint8_t b = bank_of(word_p);
        uint8_t g = group_of(b);
        auto& bk = bank[b];
        bk.t_rtp = std::max(bk.t_rtp, T_RTP);
        bk.idle_open = 0;
        t_ccd_all = std::max(t_ccd_all, T_CCD_S);
        t_ccd_grp[g] = std::max(t_ccd_grp[g], T_CCD_L);
        t_rtw = std::max(t_rtw, T_RTW);

        // Read data from DRAM array (also check write pipeline for newest uncommitted write to same word!)
        uint32_t val = mem[word_p];
        for (const auto& wp : wr_pipe) {
            if (wp.paddr == word_p) {
                for (int lane = 0; lane < 4; ++lane) {
                    if (wp.mask & (1u << lane)) {
                        uint32_t m = 0xffu << (8 * lane);
                        val = (val & ~m) | (wp.data & m);
                    }
                }
            }
        }
        rd_pipe.push_back(ReadPipeEntry{T_RL, req.src, word_p, req.beat, req.is_burst, val});

        if (req.is_burst) {
            if (req.beat == 0) burst_owner_seq = req.seq;
            req.beat++;
            if (req.beat >= 4) {
                if (burst_owner_seq == req.seq) burst_owner_seq = 0;
                queue.erase(queue.begin() + static_cast<ptrdiff_t>(idx));
            }
        } else {
            queue.erase(queue.begin() + static_cast<ptrdiff_t>(idx));
        }
    }

    void issue_wr(size_t idx) {
        auto& req = queue[idx];
        uint32_t word_p = req.is_burst ? ((req.paddr & ~3u) | req.beat) : req.paddr;
        uint8_t b = bank_of(word_p);
        uint8_t g = group_of(b);
        auto& bk = bank[b];
        bk.t_wr = std::max(bk.t_wr, T_WR_PRE);
        bk.idle_open = 0;
        t_ccd_all = std::max(t_ccd_all, T_CCD_S);
        t_ccd_grp[g] = std::max(t_ccd_grp[g], T_CCD_L);
        t_wtr_all = std::max(t_wtr_all, T_WTR_S);
        t_wtr_grp[g] = std::max(t_wtr_grp[g], T_WTR_L);

        uint8_t m = req.is_burst ? 0xfu : req.mask;
        uint32_t d = req.is_burst ? req.data[req.beat] : req.data[0];
        wr_pipe.push_back(WritePipeEntry{T_WL, word_p, m, d});

        if (req.is_burst) {
            if (req.beat == 0) burst_owner_seq = req.seq;
            req.beat++;
            if (req.beat >= 4) {
                if (burst_owner_seq == req.seq) burst_owner_seq = 0;
                queue.erase(queue.begin() + static_cast<ptrdiff_t>(idx));
            }
        } else {
            queue.erase(queue.begin() + static_cast<ptrdiff_t>(idx));
        }
    }

    // Main DRAM controller tick (runs BEFORE new admissions this cycle)
    void tick_command_bus() {
        // 1. Periodic refresh timer (active even during PD! Fires at cycle 141, 281, 421, 561...)
        if (refi_timer >= T_REFI) {
            refi_timer = 0;
            if (ref_debt < 7) ref_debt++;
            if (ref_debt >= 4) drain_latch = true;
        }
        refi_timer++;

        // Update write-drain hysteresis
        int rd_cnt = 0, wr_cnt = 0;
        for (const auto& q : queue) {
            if (q.is_write) wr_cnt++;
            else rd_cnt++;
        }
        if (wr_cnt >= WDRAIN_HIGH || (rd_cnt == 0 && wr_cnt > 0)) write_drain = true;
        else if (wr_cnt <= WDRAIN_LOW) write_drain = false;

        // Check forced work for power-down wake
        bool has_forced_trr = false;
        for (const auto& v : victim_q) {
            if (v.double_sided) has_forced_trr = true;
        }
        bool has_raa_forced = false;
        for (int b = 0; b < 4; ++b) {
            if (bank[b].raa >= 32) has_raa_forced = true;
        }
        bool need_wake = !queue.empty() || drain_latch || has_forced_trr || has_raa_forced;

        if (in_pd) {
            if (wake_cnt > 0) {
                wake_cnt--;
                if (wake_cnt == 0) {
                    in_pd = false;
                    ch_idle = 0;
                }
            } else if (need_wake) {
                wake_cnt = T_XP - 1;
                if (wake_cnt == 0) {
                    in_pd = false;
                    ch_idle = 0;
                }
            }
            decrement_timers_and_ages();
            return;
        }

        // Not in power-down: issue at most ONE command on the command bus!
        bool cmd_issued = false;

        // Priority 1: Forced Refresh Drain Latch (all-bank REFab!)
        if (!cmd_issued && drain_latch) {
            if (can_ref_ab()) {
                for (int b = 0; b < 4; ++b) {
                    bank[b].t_rfc = T_RFC_AB;
                    on_refresh_rh(b, true);
                }
                if (ref_debt > 0) ref_debt--;
                if (ref_debt <= 1) drain_latch = false;
                cmd_issued = true;
            } else if (burst_owner_seq == 0) {
                // Precharge any open bank that can precharge
                for (int b = 0; b < 4; ++b) {
                    if (can_pre(b)) {
                        issue_pre(b);
                        cmd_issued = true;
                        break;
                    }
                }
            }
            // Block normal commands while drain_latch is active!
            if (cmd_issued || drain_latch) {
                // Note: if burst_owner_seq != 0, let the active burst finish before precharging!
                if (!cmd_issued && burst_owner_seq != 0) {
                    cmd_issued = try_issue_burst_owner();
                }
                finish_cycle(cmd_issued);
                return;
            }
        }

        // Priority 2: Forced Double-Sided TRR (per-bank! Does not block other banks!)
        if (!cmd_issued && burst_owner_seq == 0) {
            for (size_t vi = 0; vi < victim_q.size(); ++vi) {
                if (!victim_q[vi].double_sided) continue;
                uint8_t b = victim_q[vi].bank;
                if (can_ref_pb(b)) {
                    bank[b].t_rfc = T_TRR_D;
                    on_trr_rh(b, victim_q[vi].row, false);
                    ref_cursor = (b + 1) & 3u;
                    victim_q.erase(victim_q.begin() + static_cast<ptrdiff_t>(vi));
                    cmd_issued = true;
                    break;
                } else if (can_pre(b)) {
                    issue_pre(b);
                    cmd_issued = true;
                    break;
                }
            }
        }

        // Priority 3: Soft Per-Bank Refresh (REFpb) when ref_debt > 0
        if (!cmd_issued && ref_debt > 0) {
            for (int k = 0; k < 4; ++k) {
                uint8_t b = (ref_cursor + k) & 3u;
                if (can_ref_pb(b)) {
                    bank[b].t_rfc = T_RFC_PB;
                    on_refresh_rh(b, false);
                    ref_cursor = (b + 1) & 3u;
                    pb_round = (pb_round + 1) & 3u;
                    if (pb_round == 0 && ref_debt > 0) ref_debt--;
                    cmd_issued = true;
                    break;
                }
            }
        }

        // Check if any bank has an urgent request (age >= AGE_STARVE)
        bool bank_has_urgent[4] = {false, false, false, false};
        for (size_t i = 0; i < queue.size(); ++i) {
            if (queue[i].age >= AGE_STARVE && !has_older_same_line(i)) {
                bank_has_urgent[bank_of(queue[i].paddr)] = true;
            }
        }

        // Priority 4: Soft TRR (victim_q non-double-sided) or RAA >= RAA_THRESH on a CLOSED bank
        // (Only when bank does not have an urgent request waiting!)
        if (!cmd_issued) {
            for (size_t vi = 0; vi < victim_q.size(); ++vi) {
                uint8_t b = victim_q[vi].bank;
                if (!bank_has_urgent[b] && can_ref_pb(b)) {
                    bank[b].t_rfc = victim_q[vi].double_sided ? T_TRR_D : T_TRR_S;
                    on_trr_rh(b, victim_q[vi].row, false);
                    ref_cursor = (b + 1) & 3u;
                    victim_q.erase(victim_q.begin() + static_cast<ptrdiff_t>(vi));
                    cmd_issued = true;
                    break;
                }
            }
        }
        if (!cmd_issued) {
            for (int b = 0; b < 4; ++b) {
                if (!bank_has_urgent[b] && bank[b].raa >= RAA_THRESH && can_ref_pb(b)) {
                    bank[b].t_rfc = T_TRR_S;
                    on_trr_rh(b, -1, true);
                    ref_cursor = (b + 1) & 3u;
                    cmd_issued = true;
                    break;
                }
            }
        }

        // Priority 5: Active burst owner MUST continue issuing its remaining beats
        if (!cmd_issued && burst_owner_seq != 0) {
            cmd_issued = try_issue_burst_owner();
        }

        // Priority 6: Normal DRAM request scheduling (FR-FCFS + starvation + write-drain)
        // Note: When burst_owner_seq != 0, only CAS is locked by the active burst;
        // other banks may still issue ACT / PRE on idle command-bus cycles between beats!
        if (!cmd_issued && !queue.empty()) {
            const bool cas_locked = (burst_owner_seq != 0);
            uint8_t burst_bank = 255;
            if (cas_locked) {
                for (const auto& q : queue) {
                    if (q.seq == burst_owner_seq) {
                        burst_bank = bank_of(q.paddr);
                        break;
                    }
                }
            }
            // Check if any bank has a forced double-sided victim blocking that bank
            bool bank_forced_trr[4] = {false, false, false, false};
            for (const auto& v : victim_q) {
                if (v.double_sided) bank_forced_trr[v.bank] = true;
            }

            // Check for urgent (starved) entries (oldest urgent entry per bank blocks younger entries on that bank!)
            bool any_urgent = false;
            bool any_urgent_rd = false;
            int bank_oldest_urg[4] = {-1, -1, -1, -1};
            for (size_t i = 0; i < queue.size(); ++i) {
                if (queue[i].age >= AGE_STARVE && !has_older_same_line(i)) {
                    uint8_t b = bank_of(queue[i].paddr);
                    if (bank_forced_trr[b]) continue;
                    any_urgent = true;
                    if (bank_oldest_urg[b] < 0 || queue[i].seq < queue[bank_oldest_urg[b]].seq) {
                        bank_oldest_urg[b] = static_cast<int>(i);
                    }
                }
            }
            for (int b = 0; b < 4; ++b) {
                if (bank_oldest_urg[b] >= 0 && !queue[bank_oldest_urg[b]].is_write) {
                    any_urgent_rd = true;
                }
            }

            // An entry i is eligible iff no strictly older urgent entry exists on the same bank!
            auto blocked_by_bank_urg = [&](size_t i) -> bool {
                uint8_t b = bank_of(queue[i].paddr);
                int u = bank_oldest_urg[b];
                return u >= 0 && static_cast<int>(i) != u;
            };

            bool prefer_write = write_drain && !any_urgent_rd && (wr_cnt > 0);
            if (rd_cnt == 0) prefer_write = true;

            auto is_better_urgent = [&](size_t i, int best) -> bool {
                if (best < 0) return true;
                const auto& q = queue[i];
                const auto& qb = queue[best];
                if (q.age != qb.age) return q.age > qb.age;
                if (q.is_write != qb.is_write) return q.is_write == prefer_write;
                return q.seq < qb.seq;
            };

            // Urgent pass: only bank_oldest_urg[b] may act on bank b!
            int u_cas_star = -1;
            bool any_urg_closed = false; // any urgent closed bank (reserves ACT against non-urgent ACTs)
            int oldest_urg_rd_hit_age = -1;
            uint64_t oldest_urg_rd_hit_seq = UINT64_MAX;
            int oldest_urg_wr_hit_age = -1;
            uint64_t oldest_urg_wr_hit_seq = UINT64_MAX;
            for (int b = 0; b < 4; ++b) {
                int u = bank_oldest_urg[b];
                if (u < 0) continue;
                uint16_t r = row_of(queue[u].paddr);
                bool is_hit = bank[b].open && bank[b].open_row == r;
                if (is_hit) {
                    if (!queue[u].is_write) {
                        if (queue[u].age > oldest_urg_rd_hit_age ||
                            (queue[u].age == oldest_urg_rd_hit_age && queue[u].seq < oldest_urg_rd_hit_seq)) {
                            oldest_urg_rd_hit_age = queue[u].age;
                            oldest_urg_rd_hit_seq = queue[u].seq;
                        }
                    } else {
                        if (queue[u].age > oldest_urg_wr_hit_age ||
                            (queue[u].age == oldest_urg_wr_hit_age && queue[u].seq < oldest_urg_wr_hit_seq)) {
                            oldest_urg_wr_hit_age = queue[u].age;
                            oldest_urg_wr_hit_seq = queue[u].seq;
                        }
                    }
                    if (is_better_urgent(static_cast<size_t>(u), u_cas_star)) u_cas_star = u;
                } else if (!bank[b].open) {
                    any_urg_closed = true;
                }
            }

            if (any_urgent) {
                int best_cas = -1;
                if (!cas_locked) {
                    for (int b = 0; b < 4; ++b) {
                        int u = bank_oldest_urg[b];
                        if (u < 0) continue;
                        const auto& q = queue[u];
                        if (q.is_write && oldest_urg_rd_hit_age >= 0 &&
                            (oldest_urg_rd_hit_age > q.age || (oldest_urg_rd_hit_age == q.age && oldest_urg_rd_hit_seq < q.seq)))
                            continue;
                        if (!q.is_write && oldest_urg_wr_hit_age >= 0 &&
                            (oldest_urg_wr_hit_age > q.age || (oldest_urg_wr_hit_age == q.age && oldest_urg_wr_hit_seq < q.seq)))
                            continue;
                        uint16_t r = row_of(q.paddr);
                        bool ok = q.is_write ? can_wr(b, r) : can_rd(b, r);
                        if (!ok) continue;
                        if (is_better_urgent(static_cast<size_t>(u), best_cas)) best_cas = u;
                    }
                }
                if (best_cas >= 0) {
                    if (queue[best_cas].is_write) issue_wr(best_cas); else issue_rd(best_cas);
                    cmd_issued = true;
                }
                if (!cmd_issued) {
                    int best_ap = -1;
                    int best_kind = 99; // 1=ACT, 2=PRE
                    for (int b = 0; b < 4; ++b) {
                        if (b == burst_bank) continue;
                        int u = bank_oldest_urg[b];
                        if (u < 0) continue;
                        uint16_t r = row_of(queue[u].paddr);
                        int kind = -1;
                        if (!bank[b].open && can_act(b)) kind = 1;
                        else if (bank[b].open && bank[b].open_row != r && can_pre(b)) kind = 2;
                        if (kind < 0) continue;
                        bool better = false;
                        if (best_ap < 0) better = true;
                        else if (kind != best_kind) better = (kind > best_kind); // Urgent PRE strictly above Urgent ACT!
                        else if (queue[u].age != queue[best_ap].age) better = (queue[u].age > queue[best_ap].age);
                        else if (queue[u].is_write != queue[best_ap].is_write) better = (queue[u].is_write == prefer_write);
                        else better = (queue[u].seq < queue[best_ap].seq);
                        if (better) { best_ap = u; best_kind = kind; }
                    }
                    if (best_ap >= 0) {
                        if (best_kind == 1) issue_act(bank_of(queue[best_ap].paddr), row_of(queue[best_ap].paddr));
                        else issue_pre(bank_of(queue[best_ap].paddr));
                        cmd_issued = true;
                    }
                }
            }

            // Helper to pick best non-urgent candidate for CAS (row hit) or PRE
            auto pick_cas = [&](bool want_write) -> int {
                if (cas_locked || u_cas_star >= 0) return -1; // active burst or urgent row-hit reserves CAS bus!
                int best = -1;
                for (size_t i = 0; i < queue.size(); ++i) {
                    const auto& q = queue[i];
                    if (q.is_write != want_write) continue;
                    if (has_older_same_line(i) || blocked_by_bank_urg(i)) continue;
                    uint8_t b = bank_of(q.paddr);
                    if (b == burst_bank || bank_forced_trr[b]) continue;
                    uint16_t r = row_of(q.paddr);
                    bool ok = want_write ? can_wr(b, r) : can_rd(b, r);
                    if (!ok) continue;
                    if (best < 0 || q.seq < queue[best].seq) best = static_cast<int>(i);
                }
                return best;
            };

            auto pick_pre = [&](bool want_write) -> int {
                int best_bank = -1;
                uint64_t best_seq = UINT64_MAX;
                for (size_t i = 0; i < queue.size(); ++i) {
                    const auto& q = queue[i];
                    if (q.is_write != want_write) continue;
                    if (has_older_same_line(i) || blocked_by_bank_urg(i)) continue;
                    uint8_t b = bank_of(q.paddr);
                    if (b == burst_bank || bank_forced_trr[b]) continue;
                    uint16_t r = row_of(q.paddr);
                    if (!bank[b].open || bank[b].open_row == r) continue;
                    if (!can_pre(b)) continue;
                    bool has_hit = false;
                    for (size_t j = 0; j < queue.size(); ++j) {
                        if (bank_of(queue[j].paddr) == b && row_of(queue[j].paddr) == bank[b].open_row &&
                            !has_older_same_line(j)) {
                            if (queue[j].is_write == want_write || (!prefer_write && !queue[j].is_write)) {
                                has_hit = true;
                                break;
                            }
                        }
                    }
                    if (has_hit) continue;
                    if (q.seq < best_seq) {
                        best_seq = q.seq;
                        best_bank = b;
                    }
                }
                return best_bank;
            };

            // If an urgent READ row-hit is waiting (e.g. for tWTR), block non-urgent WRITES so tWTR can expire!
            bool block_writes = (oldest_urg_rd_hit_age >= 0);

            if (!cmd_issued) {
                bool first_dir = prefer_write && !block_writes;
                bool second_dir = !first_dir;

                // CAS (row hit) first!
                int idx = pick_cas(first_dir);
                if (idx >= 0) {
                    if (first_dir) issue_wr(idx); else issue_rd(idx);
                    cmd_issued = true;
                }
                if (!cmd_issued && !(second_dir && block_writes)) {
                    idx = pick_cas(second_dir);
                    if (idx >= 0) {
                        if (second_dir) issue_wr(idx); else issue_rd(idx);
                        cmd_issued = true;
                    }
                }
                // ACT: pick oldest age first; on same age prefer READ over WRITE (unless write_drain), then seq!
                if (!cmd_issued && !any_urg_closed) {
                    int best = -1;
                    for (size_t i = 0; i < queue.size(); ++i) {
                        const auto& q = queue[i];
                        if (has_older_same_line(i) || blocked_by_bank_urg(i)) continue;
                        uint8_t b = bank_of(q.paddr);
                        if (b == burst_bank || bank_forced_trr[b]) continue;
                        if (!can_act(b)) continue;
                        if (best < 0) {
                            best = static_cast<int>(i);
                        } else {
                            const auto& qb = queue[best];
                            bool better = false;
                            if (q.is_write != qb.is_write) better = (q.is_write == prefer_write);
                            else if (q.age != qb.age) better = (q.age > qb.age);
                            else better = (q.seq < qb.seq);
                            if (better) best = static_cast<int>(i);
                        }
                    }
                    if (best >= 0) {
                        issue_act(bank_of(queue[best].paddr), row_of(queue[best].paddr));
                        cmd_issued = true;
                    }
                }
                // PRE
                if (!cmd_issued) {
                    int b = pick_pre(prefer_write);
                    if (b >= 0) { issue_pre(b); cmd_issued = true; }
                }
                if (!cmd_issued) {
                    int b = pick_pre(!prefer_write);
                    if (b >= 0) { issue_pre(b); cmd_issued = true; }
                }
            }
        }

        // Priority 7: Auto-precharge open-row idle timer
        if (!cmd_issued) {
            int ap_oldest_urg[4] = {-1, -1, -1, -1};
            for (size_t i = 0; i < queue.size(); ++i) {
                if (queue[i].age >= AGE_STARVE && !has_older_same_line(i)) {
                    uint8_t b = bank_of(queue[i].paddr);
                    if (ap_oldest_urg[b] < 0 || queue[i].seq < queue[ap_oldest_urg[b]].seq) {
                        ap_oldest_urg[b] = static_cast<int>(i);
                    }
                }
            }
            for (int b = 0; b < 4; ++b) {
                if (bank[b].open && bank[b].idle_open >= T_AUTOPRE && can_pre(b)) {
                    // Only if no eligible (non-blocked) pending row-hit in queue for this bank
                    bool has_hit = false;
                    for (size_t j = 0; j < queue.size(); ++j) {
                        if (bank_of(queue[j].paddr) == b && row_of(queue[j].paddr) == bank[b].open_row &&
                            !has_older_same_line(j)) {
                            if (ap_oldest_urg[b] >= 0 && static_cast<int>(j) != ap_oldest_urg[b]) continue;
                            has_hit = true;
                            break;
                        }
                    }
                    if (!has_hit) {
                        issue_pre(b);
                        cmd_issued = true;
                        break;
                    }
                }
            }
        }

        finish_cycle(cmd_issued);
    }

    bool try_issue_burst_owner() {
        for (size_t i = 0; i < queue.size(); ++i) {
            if (queue[i].seq == burst_owner_seq) {
                uint8_t b = bank_of(queue[i].paddr);
                uint16_t r = row_of(queue[i].paddr);
                if (queue[i].is_write) {
                    if (can_wr(b, r)) { issue_wr(i); return true; }
                } else {
                    if (can_rd(b, r)) { issue_rd(i); return true; }
                }
                return false;
            }
        }
        burst_owner_seq = 0;
        return false;
    }

    void decrement_timers_and_ages() {
        for (int b = 0; b < 4; ++b) {
            auto& bk = bank[b];
            if (bk.t_rcd > 0) bk.t_rcd--;
            if (bk.t_ras > 0) bk.t_ras--;
            if (bk.t_rc > 0) bk.t_rc--;
            if (bk.t_rp > 0) bk.t_rp--;
            if (bk.t_rtp > 0) bk.t_rtp--;
            if (bk.t_wr > 0) bk.t_wr--;
            if (bk.t_rfc > 0) bk.t_rfc--;
            if (bk.open && bk.idle_open < 63) bk.idle_open++;
        }
        if (t_rrd_all > 0) t_rrd_all--;
        if (t_rrd_grp[0] > 0) t_rrd_grp[0]--;
        if (t_rrd_grp[1] > 0) t_rrd_grp[1]--;
        if (t_ccd_all > 0) t_ccd_all--;
        if (t_ccd_grp[0] > 0) t_ccd_grp[0]--;
        if (t_ccd_grp[1] > 0) t_ccd_grp[1]--;
        if (t_rtw > 0) t_rtw--;
        if (t_wtr_all > 0) t_wtr_all--;
        if (t_wtr_grp[0] > 0) t_wtr_grp[0]--;
        if (t_wtr_grp[1] > 0) t_wtr_grp[1]--;
        for (int i = 0; i < 4; ++i) {
            if (faw_hist[i] > 0) faw_hist[i]--;
        }
        for (auto& q : queue) {
            if (q.age < 127) q.age++;
        }
    }

    void finish_cycle(bool cmd_issued) {
        // Check closed-bank inactivity for power-down BEFORE decrementing timers
        bool all_closed_ready = true;
        for (int b = 0; b < 4; ++b) {
            if (bank[b].open || bank[b].t_rp > 0 || bank[b].t_rfc > 0) {
                all_closed_ready = false;
                break;
            }
        }
        bool no_work = queue.empty() && rd_pipe.empty() && wr_pipe.empty() &&
                       !drain_latch && ref_debt == 0 && victim_q.empty() && !cmd_issued;
        if (all_closed_ready && no_work) {
            if (ch_idle < 63) ch_idle++;
            if (ch_idle >= T_PD_IDLE) {
                in_pd = true;
                wake_cnt = 0;
            }
        } else {
            ch_idle = 0;
        }

        decrement_timers_and_ages();
    }

    // Admit up to 3 ports simultaneously (up to pre_free_slots), rotating admission pointer!
    void admit_ports(const DramReq* offer[3], bool accepted[3], int avail) {
        accepted[0] = accepted[1] = accepted[2] = false;
        int cnt_req = 0;
        for (int p = 0; p < 3; ++p) if (offer[p]) cnt_req++;
        if (cnt_req == 0 || avail <= 0) return;

        int last_admitted = -1;
        for (int k = 0; k < 3 && avail > 0; ++k) {
            int p = (admit_ptr + k) % 3;
            if (offer[p]) {
                DramReq r = *offer[p];
                r.src = static_cast<uint8_t>(p);
                r.age = 0;
                r.beat = 0;
                r.seq = next_seq++;
                queue.push_back(r);
                accepted[p] = true;
                avail--;
                last_admitted = p;
            }
        }
        if (last_admitted >= 0) {
            admit_ptr = static_cast<uint8_t>((last_admitted + 1) % 3);
        }
    }
};

// ============================================================
// Shared 512-byte 4-way Set-Associative Write-Back Data Cache
// ============================================================
struct CacheLine {
    bool valid = false;
    bool dirty = false;
    uint16_t tag = 0; // 11 bits: p[15:5]
    uint32_t data[4] = {};
};

struct CachePortSlot {
    bool valid = false;
    bool is_write = false;
    bool missed = false; // registered miss flag from tag lookup cycle
    uint32_t paddr = 0; // 16-bit cached word addr
    uint8_t mask = 0xf;
    uint32_t wdata = 0;
};

struct CacheResp {
    bool valid = false;
    bool is_write = false;
    uint32_t rdata = 0;
};

class SharedCache {
public:
    CacheLine sets[8][4];
    uint8_t plru[8] = {}; // bit 0: root (0=left{0,1}, 1=right{2,3}), bit 1: left (0=0,1=1), bit 2: right (0=2,1=3)

    CachePortSlot port[2];
    CacheResp resp[2];

    // Weighted miss arbiter: Core 0 weight 2, Core 1 weight 1
    uint8_t arb_turn = 0;
    uint8_t arb_run = 0;

    // Refill engine
    enum RefillState { RF_IDLE, RF_REQ_DRAM, RF_WAIT_BEATS, RF_INSTALL } rf_state = RF_IDLE;
    uint8_t rf_port = 0;
    uint8_t rf_set = 0;
    uint8_t rf_way = 0;
    uint16_t rf_tag = 0;
    uint32_t rf_line_paddr = 0; // 16-bit word-aligned line base (p & ~3)
    uint32_t rf_buf[4] = {};
    uint8_t rf_word_pos = 0;
    bool rf_is_write = false;
    uint32_t rf_req_paddr = 0;
    uint8_t rf_req_mask = 0xf;
    uint32_t rf_req_wdata = 0;

    // 1-line Write-Back Buffer (WBB)
    bool wbb_valid = false;
    uint32_t wbb_line_paddr = 0;
    uint32_t wbb_data[4] = {};
    uint8_t wbb_cursor = 0; // 0..3 streaming into DramController Port 2 staging buffer

    void reset() {
        for (int s = 0; s < 8; ++s) {
            plru[s] = 0;
            for (int w = 0; w < 4; ++w) sets[s][w] = CacheLine{};
        }
        for (int c = 0; c < 2; ++c) {
            port[c] = CachePortSlot{};
            resp[c] = CacheResp{};
        }
        arb_turn = 0;
        arb_run = 0;
        rf_state = RF_IDLE;
        wbb_valid = false;
        wbb_cursor = 0;
    }

    bool is_idle_for_done() const {
        return !port[0].valid && !port[1].valid && rf_state == RF_IDLE && !wbb_valid &&
               !resp[0].valid && !resp[1].valid;
    }

    int find_way(uint8_t set, uint16_t tag) const {
        for (int w = 0; w < 4; ++w) {
            if (sets[set][w].valid && sets[set][w].tag == tag) return w;
        }
        return -1;
    }

    uint8_t pick_victim_way(uint8_t set) const {
        for (int w = 0; w < 4; ++w) {
            if (!sets[set][w].valid) return static_cast<uint8_t>(w);
        }
        uint8_t b = plru[set];
        if ((b & 1u) == 0) {
            return (b & 2u) ? 1u : 0u;
        } else {
            return (b & 4u) ? 3u : 2u;
        }
    }

    void touch_plru(uint8_t set, uint8_t way) {
        uint8_t& b = plru[set];
        if (way < 2) {
            b |= 1u; // root -> right
            if (way == 0) b |= 2u; // left -> 1
            else b &= ~2u;         // left -> 0
        } else {
            b &= ~1u; // root -> left
            if (way == 2) b |= 4u; // right -> 3
            else b &= ~4u;         // right -> 2
        }
    }

    static uint32_t merge_word(uint32_t cur, uint32_t val, uint8_t mask) {
        uint32_t out = cur;
        for (int lane = 0; lane < 4; ++lane) {
            if (mask & (1u << lane)) {
                uint32_t m = 0xffu << (8 * lane);
                out = (out & ~m) | (val & m);
            }
        }
        return out;
    }

    bool conflicts_wbb(uint32_t paddr, const DramController& dram) const {
        uint32_t line_base = paddr & ~3u;
        if (wbb_valid && wbb_line_paddr == line_base) return true;
        if (dram.wb_stage_count > 0 && dram.wb_stage_addr == line_base) return true;
        return false;
    }

    // Step cache state & return optional Port 2 DRAM request (refill or staged WB)
    // Exact pipeline:
    //   Cycle t+1: lookup -> HIT (returns resp) or MISS -> immediately arbitrates RF_IDLE -> RF_REQ_DRAM
    //              (evicting dirty victim into WBB on start if WBB free!)
    //   Cycle t+2: RF_REQ_DRAM offers to Port 2 -> accepted -> RF_WAIT_BEATS
    //   Beat 3 arrives -> rf_state = RF_INSTALL
    //   Next cycle: RF_INSTALL writes line into cache array, frees rf_state = RF_IDLE (so waiting miss can start!)
    //   Next cycle: port[rf_port] naturally HITS the newly installed line and returns resp!
    void tick(DramController& dram, bool& p2_has_req, DramReq& p2_req) {
        resp[0] = CacheResp{};
        resp[1] = CacheResp{};
        p2_has_req = false;

        RefillState pre_rf_state = rf_state;
        int pre_wb_stage_count = dram.wb_stage_count;

        // 1. Port 2 offer to DramController (from pre-edge state!)
        // Refill read has priority over staged WB? Or staged WB first?
        // Note: on dirty eviction, RF_REQ_DRAM enters on cycle +1 while WBB takes 4 cycles to stage,
        // so refill goes BEFORE its own WB! If a previous WB is full, check priority!
        if (pre_wb_stage_count == 4) {
            p2_has_req = true;
            p2_req = DramReq{};
            p2_req.src = 2;
            p2_req.paddr = dram.wb_stage_addr;
            p2_req.is_write = true;
            p2_req.is_burst = true;
            for (int i = 0; i < 4; ++i) p2_req.data[i] = dram.wb_stage_data[i];
        } else if (pre_rf_state == RF_REQ_DRAM) {
            p2_has_req = true;
            p2_req = DramReq{};
            p2_req.src = 2;
            p2_req.paddr = rf_line_paddr;
            p2_req.is_write = false;
            p2_req.is_burst = true;
        }

        // 2. Stream 1 word per cycle from WBB into DramController Port 2 staging buffer
        if (wbb_valid && dram.wb_stage_count < 4) {
            if (dram.wb_stage_count == 0) dram.wb_stage_addr = wbb_line_paddr;
            if (dram.wb_stage_addr == wbb_line_paddr) {
                dram.wb_stage_data[dram.wb_stage_count++] = wbb_data[wbb_cursor++];
                if (wbb_cursor >= 4) {
                    wbb_valid = false;
                    wbb_cursor = 0;
                }
            }
        }

        // 3. Install completed refill (from pre-edge RF_INSTALL!)
        // Writes line into cache array and frees refill engine; ports hit on next cycle!
        bool installed_this_cycle = false;
        if (pre_rf_state == RF_INSTALL) {
            auto& line = sets[rf_set][rf_way];
            line.valid = true;
            line.dirty = false;
            line.tag = rf_tag;
            for (int i = 0; i < 4; ++i) line.data[i] = rf_buf[i];
            touch_plru(rf_set, rf_way);
            rf_state = RF_IDLE;
            installed_this_cycle = true;
        }

        // 4. Receive refill beat from DRAM Port 2 (transitions to RF_INSTALL for NEXT cycle!)
        if (pre_rf_state == RF_WAIT_BEATS && dram.resp_port[2].valid) {
            rf_buf[rf_word_pos++] = dram.resp_port[2].data;
            if (rf_word_pos >= 4) {
                rf_state = RF_INSTALL;
            }
        }

        // 5. Service cache lookups on both ports (hits complete immediately!)
        // Note: Tag/data lookup sees the pre-edge cache array (a line installed by RF_INSTALL this cycle
        // becomes visible to BOTH ports on the NEXT cycle, not earlier to the non-owner port!).
        bool miss_req[2] = {false, false};
        for (int c = 0; c < 2; ++c) {
            if (!port[c].valid) continue;
            if (pre_rf_state != RF_IDLE && rf_port == c) continue; // owns active refill (even if installed this cycle, hits next cycle!)
            uint32_t p = port[c].paddr;
            uint8_t set = (p >> 2) & 7u;
            uint16_t tag = (p >> 5) & 0x7ffu;
            if (installed_this_cycle && set == rf_set && tag == rf_tag) continue;
            int w = find_way(set, tag);
            if (w >= 0) {
                uint8_t woff = p & 3u;
                if (port[c].is_write) {
                    sets[set][w].data[woff] = merge_word(sets[set][w].data[woff], port[c].wdata, port[c].mask);
                    sets[set][w].dirty = true;
                    resp[c] = CacheResp{true, true, 0};
                } else {
                    resp[c] = CacheResp{true, false, sets[set][w].data[woff]};
                }
                touch_plru(set, static_cast<uint8_t>(w));
                port[c].valid = false;
                port[c].missed = false;
            } else {
                if (!conflicts_wbb(p, dram)) {
                    miss_req[c] = true;
                }
            }
        }

        // 6. Arbitrate refill engine if rf_state == RF_IDLE (including right after RF_INSTALL frees it!)
        if (rf_state == RF_IDLE && (miss_req[0] || miss_req[1])) {
            uint8_t winner = 0;
            bool contested = miss_req[0] && miss_req[1];
            if (contested) {
                winner = arb_turn;
            } else {
                winner = miss_req[0] ? 0u : 1u;
            }
            uint32_t p = port[winner].paddr;
            uint8_t set = (p >> 2) & 7u;
            uint8_t way = pick_victim_way(set);
            auto& victim = sets[set][way];
            // If dirty victim and WBB is still busy, stall refill start until WBB frees!
            if (!(victim.valid && victim.dirty && wbb_valid)) {
                if (contested) {
                    arb_run++;
                    uint8_t limit = (arb_turn == 0) ? 2u : 1u;
                    if (arb_run >= limit) {
                        arb_turn ^= 1u;
                        arb_run = 0;
                    }
                }
                if (victim.valid && victim.dirty) {
                    wbb_valid = true;
                    wbb_line_paddr = (static_cast<uint32_t>(victim.tag) << 5) | (static_cast<uint32_t>(set) << 2);
                    for (int i = 0; i < 4; ++i) wbb_data[i] = victim.data[i];
                    wbb_cursor = 0;
                }
                victim.valid = false;
                victim.dirty = false;
                rf_state = RF_REQ_DRAM;
                rf_port = winner;
                rf_set = set;
                rf_way = way;
                rf_tag = (p >> 5) & 0x7ffu;
                rf_line_paddr = p & ~3u;
                rf_word_pos = 0;
                rf_is_write = port[winner].is_write;
                rf_req_paddr = p;
                rf_req_mask = port[winner].mask;
                rf_req_wdata = port[winner].wdata;
            }
        }
    }

    void on_port2_accepted(DramController& dram, bool was_wb) {
        if (was_wb) {
            dram.wb_stage_count = 0;
        } else if (rf_state == RF_REQ_DRAM) {
            rf_state = RF_WAIT_BEATS;
            rf_word_pos = 0;
        }
    }
};

// ============================================================
// Processor Core (In-order, Fetch FIFO, BTB, Mul/Div, Store FIFO)
// ============================================================
struct FetchedInst {
    uint32_t pc = 0;
    uint32_t expanded = 0;
    uint32_t pred_next_pc = 0;
    uint8_t len = 4;
    bool illegal = false;
};

struct BtbEntry {
    bool valid = false;
    uint32_t tag = 0;
    uint32_t target = 0;
    bool taken = false;
};

struct StoreFifoEntry {
    uint32_t word_addr = 0; // addr >> 2 (full 30-bit word address)
    uint8_t mask = 0;       // 4-bit byte enable
    uint32_t data = 0;      // lane-aligned 32-bit word
};

struct RetireEvent {
    bool valid = false;
    uint32_t pc = 0;
    uint32_t npc = 0;
    uint32_t enc = 0;
    bool has_mem = false;
    uint32_t mem_addr = 0;
    uint32_t mem_val = 0;
};

struct CoreOffer {
    bool valid = false;
    bool is_write = false;
    uint8_t path = 0;    // 0=unmapped, 1=cached, 2=direct
    uint32_t paddr = 0;  // physical word addr for path 1 or 2
    uint8_t mask = 0xf;
    uint32_t data = 0;
};

class Core {
public:
    uint8_t id = 0;
    std::array<uint32_t, IMEM_WORDS> imem{};
    uint32_t regs[32] = {};

    // Fetch state
    uint32_t fetch_pc = 0;
    bool pending_fetch = false;
    uint32_t pending_fetch_addr = 0; // byte PC whose word was fetched
    bool pending_fetch_stale = false;
    bool split_valid = false;
    uint32_t split_pc = 0;
    uint16_t split_lo = 0;
    std::deque<FetchedInst> if_fifo;
    BtbEntry btb[16];

    // Execute state
    enum ExState {
        EX_IDLE,
        EX_COMMIT,
        EX_MUL,
        EX_DIV,
        EX_LOAD_WAIT,
        EX_STORE_WAIT,
        EX_FENCE_WAIT,
        EX_HALTED
    } ex_state = EX_IDLE;

    FetchedInst ex_fi{};
    DecodedInst ex_dec{};
    uint32_t ex_rs1_val = 0;
    uint32_t ex_rs2_val = 0;
    uint32_t ex_result = 0;
    uint32_t ex_next_pc = 0;
    uint32_t ex_mem_addr = 0;
    uint32_t ex_mem_val = 0;
    bool ex_has_mem = false;
    bool ex_br_taken = false;
    uint32_t ex_br_target = 0;
    bool ex_redirect = false;
    bool ex_trap = false;

    // Multiplier / Divider state
    uint32_t mul_rem = 0;
    int div_iter = 0;

    // LSU / Store FIFO / Data port state
    std::deque<StoreFifoEntry> store_fifo;
    bool held_store_valid = false;
    CoreOffer held_store{};
    bool load_req_valid = false;
    CoreOffer load_req{};
    uint8_t load_saved_mask = 0;
    uint32_t load_saved_data = 0;
    bool read_in_flight = false;
    uint8_t read_src = 0; // 0=unmapped, 1=cached, 2=direct
    bool cached_wr_resp_pending = false;
    bool unmap_resp_valid = false;

    // Event slot & checkpointing
    RetireEvent event_slot{};
    uint32_t retired = 0;
    uint32_t ckpt_idx = 0;
    uint32_t last_ckpt_cycle = 0;
    uint32_t crc = 0xffffffffu;
    bool timeout_exceeded = false;

    void reset(uint8_t core_id, bool zero_imem = true) {
        id = core_id;
        if (zero_imem) imem.fill(0);
        std::memset(regs, 0, sizeof(regs));
        fetch_pc = 0;
        pending_fetch = false;
        pending_fetch_addr = 0;
        pending_fetch_stale = false;
        split_valid = false;
        split_pc = 0;
        split_lo = 0;
        if_fifo.clear();
        for (int i = 0; i < 16; ++i) btb[i] = BtbEntry{};
        ex_state = EX_IDLE;
        store_fifo.clear();
        held_store_valid = false;
        load_req_valid = false;
        read_in_flight = false;
        read_src = 0;
        cached_wr_resp_pending = false;
        unmap_resp_valid = false;
        event_slot = RetireEvent{};
        retired = 0;
        ckpt_idx = 0;
        last_ckpt_cycle = 0;
        crc = 0xffffffffu;
        timeout_exceeded = false;
    }

    bool is_halted_and_drained() const {
        return ex_state == EX_HALTED && !event_slot.valid && store_fifo.empty() &&
               !held_store_valid && !load_req_valid && !read_in_flight &&
               !cached_wr_resp_pending && !unmap_resp_valid;
    }

    static uint8_t addr_path(uint32_t addr) {
        uint32_t hi = addr >> 28;
        if (hi == 1u) return 1u;
        if (hi == 2u) return 2u;
        return 0u;
    }

    static uint32_t addr_paddr(uint32_t addr, uint8_t path) {
        uint32_t low = (addr >> 2) & 0xffffu;
        if (path == 1u) return low;
        if (path == 2u) return 0x10000u | low;
        return 0u;
    }

    static uint32_t extract_load(uint32_t word, uint32_t byte_off, uint8_t funct3) {
        uint32_t shifted = word >> (8 * byte_off);
        switch (funct3) {
            case 0: return static_cast<uint32_t>(sext(shifted & 0xffu, 8));       // lb
            case 1: return static_cast<uint32_t>(sext(shifted & 0xffffu, 16));    // lh
            case 2: return word;                                                   // lw
            case 4: return shifted & 0xffu;                                        // lbu
            case 5: return shifted & 0xffffu;                                      // lhu
            default: return 0;
        }
    }

    void check_store_fifo_fwd(uint32_t word_addr, uint8_t& out_mask, uint32_t& out_data) const {
        out_mask = 0;
        out_data = 0;
        // Oldest to newest -> newest overwrites!
        for (const auto& e : store_fifo) {
            if (e.word_addr == word_addr) {
                for (int lane = 0; lane < 4; ++lane) {
                    if (e.mask & (1u << lane)) {
                        uint32_t m = 0xffu << (8 * lane);
                        out_data = (out_data & ~m) | (e.data & m);
                        out_mask |= static_cast<uint8_t>(1u << lane);
                    }
                }
            }
        }
    }

    // Step 1: Consume event_slot (checkpointing!)
    void step_event_sink(uint32_t cycle, std::vector<CheckpointRecord>& records) {
        if (!event_slot.valid) return;
        if (retired >= MAX_RETIRED) {
            timeout_exceeded = true;
            event_slot.valid = false;
            return;
        }
        crc = crc32_word(crc, event_slot.pc);
        crc = crc32_word(crc, event_slot.npc);
        crc = crc32_word(crc, event_slot.enc);
        if (event_slot.has_mem) {
            crc = crc32_word(crc, event_slot.mem_addr);
            crc = crc32_word(crc, event_slot.mem_val);
        }
        retired++;
        if ((retired % CKPT_INTERVAL) == 0) {
            CheckpointRecord rec;
            rec.id = static_cast<uint32_t>(id) | (ckpt_idx << 1);
            rec.delta = cycle - last_ckpt_cycle;
            rec.crc = crc ^ 0xffffffffu;
            records.push_back(rec);
            ckpt_idx++;
            last_ckpt_cycle = cycle;
        }
        event_slot.valid = false;
    }

    // Step 2: Fetch stage (uses pre-edge if_fifo size, runs before redirect commits!)
    void step_fetch(size_t pre_if_size) {
        if (ex_state == EX_HALTED) return;

        if (pending_fetch) {
            // Response arrives this cycle
            pending_fetch = false;
            if (!pending_fetch_stale) {
                uint32_t word_idx = (pending_fetch_addr >> 2) & 0xfffu;
                uint32_t word = imem[word_idx];
                if (split_valid) {
                    uint32_t raw32 = (static_cast<uint32_t>(word & 0xffffu) << 16) | split_lo;
                    uint32_t pc = split_pc;
                    split_valid = false;
                    push_fetched_inst(pc, raw32, 4);
                } else if ((pending_fetch_addr & 2u) == 0) {
                    uint16_t lo = static_cast<uint16_t>(word & 0xffffu);
                    if ((lo & 3u) != 3u) {
                        push_fetched_inst(pending_fetch_addr, lo, 2);
                    } else {
                        push_fetched_inst(pending_fetch_addr, word, 4);
                    }
                } else {
                    uint16_t hi = static_cast<uint16_t>(word >> 16);
                    if ((hi & 3u) != 3u) {
                        push_fetched_inst(pending_fetch_addr, hi, 2);
                    } else {
                        split_valid = true;
                        split_pc = pending_fetch_addr;
                        split_lo = hi;
                        fetch_pc = pending_fetch_addr + 2u;
                    }
                }
            }
            pending_fetch_stale = false;
        } else {
            // Offer new fetch if pre-edge FIFO had room
            if (pre_if_size < 4) {
                pending_fetch = true;
                pending_fetch_addr = fetch_pc;
                pending_fetch_stale = false;
            }
        }
    }

    void push_fetched_inst(uint32_t pc, uint32_t raw, uint8_t len) {
        FetchedInst fi;
        fi.pc = pc;
        fi.len = len;
        uint32_t exp = 0;
        bool ok = false;
        if (len == 2) {
            ok = expand_compact(static_cast<uint16_t>(raw), exp);
        } else {
            exp = raw;
            ok = decode_32(exp).valid;
        }
        fi.expanded = exp;
        fi.illegal = !ok;
        bool is_cond = ok && ((exp & 0x7fu) == 0x63u);
        uint32_t next_pc = pc + len;
        if (is_cond) {
            uint32_t idx = (pc >> 1) & 0xfu;
            uint32_t tag = pc >> 5;
            if (btb[idx].valid && btb[idx].tag == tag && btb[idx].taken) {
                next_pc = btb[idx].target;
            }
        }
        fi.pred_next_pc = next_pc;
        fetch_pc = next_pc;
        if_fifo.push_back(fi);
    }

    void apply_redirect(uint32_t target_pc) {
        fetch_pc = target_pc;
        if_fifo.clear();
        split_valid = false;
        if (pending_fetch) pending_fetch_stale = true;
    }

    // Step 3: Receive data responses (cache/direct/unmap) and step Execute!
    // Uses pre-edge if_fifo (so an inst pushed by fetch on this same cycle cannot be popped until next cycle!)
    // Returns true + redirect_pc if execute triggered a redirect/halt on this edge!
    void step_execute(const CacheResp& cresp, const DramResp& dresp, bool pre_if_empty,
                      bool& out_redirect, uint32_t& out_redirect_pc, bool& out_halted_now) {
        out_redirect = false;
        out_redirect_pc = 0;
        out_halted_now = false;

        // Track cached write response
        if (cresp.valid && cresp.is_write) {
            cached_wr_resp_pending = false;
        }

        // Check incoming read response
        bool got_read_resp = false;
        uint32_t read_word = 0;
        if (read_in_flight) {
            if (read_src == 0 && unmap_resp_valid) {
                got_read_resp = true;
                read_word = 0;
                unmap_resp_valid = false;
                read_in_flight = false;
            } else if (read_src == 1 && cresp.valid && !cresp.is_write) {
                got_read_resp = true;
                read_word = cresp.rdata;
                read_in_flight = false;
            } else if (read_src == 2 && dresp.valid) {
                got_read_resp = true;
                read_word = dresp.data;
                read_in_flight = false;
            }
        }

        switch (ex_state) {
            case EX_HALTED:
                break;

            case EX_IDLE: {
                if (pre_if_empty) break;
                ex_fi = if_fifo.front();
                if_fifo.pop_front();
                ex_dec = ex_fi.illegal ? DecodedInst{} : decode_32(ex_fi.expanded);
                ex_has_mem = false;
                ex_redirect = false;
                ex_trap = false;
                ex_br_taken = false;
                ex_next_pc = ex_fi.pc + ex_fi.len;

                if (ex_fi.illegal || !ex_dec.valid) {
                    ex_trap = true;
                    ex_next_pc = 0;
                    ex_redirect = true;
                    ex_state = EX_COMMIT;
                    break;
                }
                if (ex_dec.is_ebreak) {
                    ex_state = EX_HALTED;
                    out_halted_now = true;
                    break;
                }

                ex_rs1_val = regs[ex_dec.rs1];
                ex_rs2_val = regs[ex_dec.rs2];

                if (ex_dec.is_mul) {
                    uint32_t mag_b = ex_rs2_val;
                    if (ex_dec.funct3 == 1) { // mulh: signed * signed -> magnitude of b
                        int64_t sb = static_cast<int32_t>(ex_rs2_val);
                        mag_b = static_cast<uint32_t>(sb < 0 ? -sb : sb);
                    }
                    mul_rem = mag_b;
                    // Compute exact architectural result now
                    int64_t sa = static_cast<int32_t>(ex_rs1_val);
                    int64_t sb = static_cast<int32_t>(ex_rs2_val);
                    uint64_t ua = ex_rs1_val;
                    uint64_t ub = ex_rs2_val;
                    if (ex_dec.funct3 == 0) ex_result = static_cast<uint32_t>(ua * ub);
                    else if (ex_dec.funct3 == 1) ex_result = static_cast<uint32_t>((sa * sb) >> 32);
                    else if (ex_dec.funct3 == 2) ex_result = static_cast<uint32_t>((sa * static_cast<int64_t>(ub)) >> 32);
                    else ex_result = static_cast<uint32_t>((ua * ub) >> 32);
                    ex_state = EX_MUL;
                } else if (ex_dec.is_div) {
                    div_iter = 32;
                    int32_t sa = static_cast<int32_t>(ex_rs1_val);
                    int32_t sb = static_cast<int32_t>(ex_rs2_val);
                    uint32_t ua = ex_rs1_val;
                    uint32_t ub = ex_rs2_val;
                    if (ex_dec.funct3 == 4) { // div
                        if (sb == 0) ex_result = 0xffffffffu;
                        else if (sa == INT32_MIN && sb == -1) ex_result = static_cast<uint32_t>(INT32_MIN);
                        else ex_result = static_cast<uint32_t>(sa / sb);
                    } else if (ex_dec.funct3 == 5) { // divu
                        ex_result = (ub == 0) ? 0xffffffffu : (ua / ub);
                    } else if (ex_dec.funct3 == 6) { // rem
                        if (sb == 0) ex_result = ua;
                        else if (sa == INT32_MIN && sb == -1) ex_result = 0;
                        else ex_result = static_cast<uint32_t>(sa % sb);
                    } else { // remu
                        ex_result = (ub == 0) ? ua : (ua % ub);
                    }
                    ex_state = EX_DIV;
                } else if (ex_dec.is_load) {
                    uint32_t addr = ex_rs1_val + static_cast<uint32_t>(ex_dec.imm);
                    bool misalign = ((ex_dec.funct3 == 1 || ex_dec.funct3 == 5) && (addr & 1u)) ||
                                    (ex_dec.funct3 == 2 && (addr & 3u));
                    if (misalign) {
                        ex_trap = true;
                        ex_next_pc = 0;
                        ex_redirect = true;
                        ex_state = EX_COMMIT;
                        break;
                    }
                    ex_mem_addr = addr;
                    ex_has_mem = true;
                    uint8_t fwd_mask = 0;
                    uint32_t fwd_data = 0;
                    check_store_fifo_fwd(addr >> 2, fwd_mask, fwd_data);
                    if (fwd_mask == 0xfu) {
                        // Full aligned word covered -> local forwarding!
                        uint32_t val = extract_load(fwd_data, addr & 3u, ex_dec.funct3);
                        ex_result = val;
                        ex_mem_val = val;
                        ex_state = EX_COMMIT;
                    } else {
                        load_saved_mask = fwd_mask;
                        load_saved_data = fwd_data;
                        uint8_t pth = addr_path(addr);
                        load_req = CoreOffer{true, false, pth, addr_paddr(addr, pth), 0xfu, 0};
                        load_req_valid = true;
                        ex_state = EX_LOAD_WAIT;
                    }
                } else if (ex_dec.is_store) {
                    uint32_t addr = ex_rs1_val + static_cast<uint32_t>(ex_dec.imm);
                    bool misalign = (ex_dec.funct3 == 1 && (addr & 1u)) ||
                                    (ex_dec.funct3 == 2 && (addr & 3u));
                    if (misalign) {
                        ex_trap = true;
                        ex_next_pc = 0;
                        ex_redirect = true;
                        ex_state = EX_COMMIT;
                        break;
                    }
                    ex_mem_addr = addr;
                    ex_has_mem = true;
                    if (ex_dec.funct3 == 0) ex_mem_val = ex_rs2_val & 0xffu;
                    else if (ex_dec.funct3 == 1) ex_mem_val = ex_rs2_val & 0xffffu;
                    else ex_mem_val = ex_rs2_val;
                    ex_state = EX_STORE_WAIT;
                } else if (ex_dec.is_fence || ex_dec.is_fence_i) {
                    ex_redirect = ex_dec.is_fence_i;
                    ex_state = EX_FENCE_WAIT;
                } else {
                    // Single-cycle ALU / branch / jump
                    compute_alu_or_ctrl();
                    ex_state = EX_COMMIT;
                }
                break;
            }

            case EX_MUL: {
                mul_rem >>= 1;
                if (mul_rem == 0) {
                    ex_state = EX_COMMIT;
                }
                break;
            }

            case EX_DIV: {
                div_iter--;
                if (div_iter <= 0) {
                    ex_state = EX_COMMIT;
                }
                break;
            }

            case EX_LOAD_WAIT: {
                if (got_read_resp) {
                    uint32_t merged = read_word;
                    for (int lane = 0; lane < 4; ++lane) {
                        if (load_saved_mask & (1u << lane)) {
                            uint32_t m = 0xffu << (8 * lane);
                            merged = (merged & ~m) | (load_saved_data & m);
                        }
                    }
                    uint32_t val = extract_load(merged, ex_mem_addr & 3u, ex_dec.funct3);
                    ex_result = val;
                    ex_mem_val = val;
                    // Retires next cycle (EX_COMMIT)? Check!
                    // Option 1: pop & offer on edge t, resp arrives t+1, commit on edge t+2 (3 cycles total!)
                    ex_state = EX_COMMIT;
                }
                break;
            }

            case EX_STORE_WAIT: {
                if (store_fifo.size() < 4) {
                    uint32_t off = ex_mem_addr & 3u;
                    uint8_t mask = 0;
                    if (ex_dec.funct3 == 0) mask = static_cast<uint8_t>(1u << off);
                    else if (ex_dec.funct3 == 1) mask = static_cast<uint8_t>(3u << off);
                    else mask = 0xfu;
                    uint32_t lane_data = ex_mem_val << (8 * off);
                    store_fifo.push_back(StoreFifoEntry{ex_mem_addr >> 2, mask, lane_data});
                    commit_retire();
                    ex_state = EX_IDLE;
                }
                break;
            }

            case EX_FENCE_WAIT: {
                if (store_fifo.empty() && !held_store_valid) {
                    if (ex_redirect) {
                        out_redirect = true;
                        out_redirect_pc = ex_next_pc;
                    }
                    commit_retire();
                    ex_state = EX_IDLE;
                }
                break;
            }

            case EX_COMMIT: {
                if (ex_trap) {
                    out_redirect = true;
                    out_redirect_pc = 0;
                    ex_state = EX_IDLE;
                } else {
                    if (ex_dec.is_cond_br) {
                        uint32_t idx = (ex_fi.pc >> 1) & 0xfu;
                        btb[idx] = BtbEntry{true, ex_fi.pc >> 5, ex_br_target, ex_br_taken};
                    }
                    if (ex_redirect) {
                        out_redirect = true;
                        out_redirect_pc = ex_next_pc;
                    }
                    if (writes_rd() && ex_dec.rd != 0) {
                        regs[ex_dec.rd] = ex_result;
                    }
                    commit_retire();
                    ex_state = EX_IDLE;
                }
                break;
            }
        }
    }

    bool writes_rd() const {
        return ex_dec.opcode == 0x37 || ex_dec.opcode == 0x17 || ex_dec.opcode == 0x6f ||
               ex_dec.opcode == 0x67 || ex_dec.opcode == 0x03 || ex_dec.opcode == 0x13 ||
               ex_dec.opcode == 0x33;
    }

    void commit_retire() {
        event_slot = RetireEvent{true, ex_fi.pc, ex_next_pc, ex_fi.expanded,
                                 ex_has_mem, ex_mem_addr, ex_mem_val};
    }

    void compute_alu_or_ctrl() {
        uint32_t a = ex_rs1_val, b = ex_rs2_val;
        int32_t sa = static_cast<int32_t>(a), sb = static_cast<int32_t>(b);
        uint32_t imm = static_cast<uint32_t>(ex_dec.imm);
        switch (ex_dec.opcode) {
            case 0x37: ex_result = imm; break;
            case 0x17: ex_result = ex_fi.pc + imm; break;
            case 0x6f:
                ex_result = ex_fi.pc + ex_fi.len;
                ex_next_pc = ex_fi.pc + imm;
                ex_redirect = (ex_next_pc != ex_fi.pred_next_pc);
                break;
            case 0x67:
                ex_result = ex_fi.pc + ex_fi.len;
                ex_next_pc = (a + imm) & ~1u;
                ex_redirect = (ex_next_pc != ex_fi.pred_next_pc);
                break;
            case 0x63:
                ex_br_target = ex_fi.pc + imm;
                switch (ex_dec.funct3) {
                    case 0: ex_br_taken = (a == b); break;
                    case 1: ex_br_taken = (a != b); break;
                    case 4: ex_br_taken = (sa < sb); break;
                    case 5: ex_br_taken = (sa >= sb); break;
                    case 6: ex_br_taken = (a < b); break;
                    case 7: ex_br_taken = (a >= b); break;
                }
                ex_next_pc = ex_br_taken ? ex_br_target : (ex_fi.pc + ex_fi.len);
                ex_redirect = (ex_next_pc != ex_fi.pred_next_pc);
                break;
            case 0x13:
                switch (ex_dec.funct3) {
                    case 0: ex_result = a + imm; break;
                    case 1: ex_result = a << (imm & 31u); break;
                    case 2: ex_result = (sa < ex_dec.imm) ? 1u : 0u; break;
                    case 3: ex_result = (a < imm) ? 1u : 0u; break;
                    case 4: ex_result = a ^ imm; break;
                    case 5: ex_result = (ex_dec.funct7 == 0x20) ? static_cast<uint32_t>(sa >> (imm & 31u)) : (a >> (imm & 31u)); break;
                    case 6: ex_result = a | imm; break;
                    case 7: ex_result = a & imm; break;
                }
                break;
            case 0x33:
                switch (ex_dec.funct3) {
                    case 0: ex_result = (ex_dec.funct7 == 0x20) ? (a - b) : (a + b); break;
                    case 1: ex_result = a << (b & 31u); break;
                    case 2: ex_result = (sa < sb) ? 1u : 0u; break;
                    case 3: ex_result = (a < b) ? 1u : 0u; break;
                    case 4: ex_result = a ^ b; break;
                    case 5: ex_result = (ex_dec.funct7 == 0x20) ? static_cast<uint32_t>(sa >> (b & 31u)) : (a >> (b & 31u)); break;
                    case 6: ex_result = a | b; break;
                    case 7: ex_result = a & b; break;
                }
                break;
        }
    }

    // Step 4: Build this core's data port offer for the current cycle
    // Uses pre-edge store_fifo (so a store pushed on this cycle is offered starting next cycle!),
    // while a load decoded this cycle CAN offer immediately!
    CoreOffer get_data_offer(bool pre_store_nonempty, const StoreFifoEntry& pre_store_front, bool pre_rif,
                             bool& is_from_held_store, bool& is_from_store_fifo) const {
        is_from_held_store = false;
        is_from_store_fifo = false;
        if (held_store_valid) {
            is_from_held_store = true;
            return held_store;
        }
        if (load_req_valid && !pre_rif) {
            return load_req;
        }
        if (pre_store_nonempty && !pre_rif) {
            uint32_t byte_addr = pre_store_front.word_addr << 2;
            uint8_t pth = addr_path(byte_addr);
            is_from_store_fifo = true;
            return CoreOffer{true, true, pth, addr_paddr(byte_addr, pth), pre_store_front.mask, pre_store_front.data};
        }
        return CoreOffer{};
    }

    void complete_data_offer(const CoreOffer& off, bool is_from_held, bool is_from_fifo, bool accepted) {
        if (!off.valid) return;
        if (accepted) {
            if (!off.is_write) {
                load_req_valid = false;
                read_in_flight = true;
                read_src = off.path;
                if (off.path == 0) unmap_resp_valid = true;
            } else {
                if (is_from_held) {
                    held_store_valid = false;
                }
                if (is_from_fifo) {
                    store_fifo.pop_front();
                }
                if (off.path == 1) cached_wr_resp_pending = true;
            }
        } else {
            // Refused offer: if it was a fresh store from FIFO, hold it and pop?
            // Wait: "Posted writes enter the store FIFO at retirement if there is space and leave it at downstream acceptance. Only the head supplies a write offer."
            // So do NOT pop from store_fifo until accepted; just latch held_store_valid so load can't preempt!
            if (off.is_write && is_from_fifo) {
                held_store_valid = true;
                held_store = off;
            }
        }
    }
};

} // namespace sim

// ============================================================
// Top-level DualCoreSystem
// ============================================================
class DualCoreSystem {
public:
    sim::Core core[2];
    sim::SharedCache cache;
    sim::DramController dram;

    uint32_t cycle = 0;
    bool running = false;
    bool done = false;
    bool timeout = false;
    std::vector<sim::CheckpointRecord> records;

    DualCoreSystem() { reset_all(); }

    void reset_all() {
        core[0].reset(0, true);
        core[1].reset(1, true);
        cache.reset();
        dram.reset(true);
        cycle = 0;
        running = false;
        done = false;
        timeout = false;
        records.clear();
    }

    void start() {
        // Keep loaded IMEM and DRAM; reset dynamic state?
        // Harness always writes reset (2), then loads IMEM/DRAM, then writes start (1).
        running = true;
        done = false;
        timeout = false;
    }

    void tick() {
        if (!running || done) return;
        cycle++;

        // 1. Advance DRAM pipelines (deliver responses to Port 0, 1, 2)
        dram.step_pipelines();

        // 2. Advance Shared Cache (consumes DRAM Port 2 resp, services hits/refill/WBB, produces Port 2 offer)
        bool p2_has_req = false;
        sim::DramReq p2_req{};
        cache.tick(dram, p2_has_req, p2_req);
        bool p2_is_wb = p2_has_req && p2_req.is_write;

        // 3. Advance Core event sinks (Core 0 before Core 1 on ties!)
        core[0].step_event_sink(cycle, records);
        core[1].step_event_sink(cycle, records);
        if (core[0].timeout_exceeded || core[1].timeout_exceeded) {
            timeout = true;
            done = true;
            running = false;
            return;
        }

        // 4. Snapshot pre-edge core FIFO states before stepping Execute & Fetch!
        size_t pre_if_size[2] = {core[0].if_fifo.size(), core[1].if_fifo.size()};
        bool pre_if_empty[2] = {core[0].if_fifo.empty(), core[1].if_fifo.empty()};
        bool pre_st_nonempty[2] = {!core[0].store_fifo.empty(), !core[1].store_fifo.empty()};
        bool pre_rif[2] = {core[0].read_in_flight, core[1].read_in_flight};
        sim::StoreFifoEntry pre_st_front[2];
        for (int c = 0; c < 2; ++c) {
            if (pre_st_nonempty[c]) pre_st_front[c] = core[c].store_fifo.front();
        }

        // 5. Advance Core Execute (using pre-edge if_fifo) & Fetch (using pre-edge if_fifo size), then apply redirects!
        for (int c = 0; c < 2; ++c) {
            bool redir = false, halted_now = false;
            uint32_t redir_pc = 0;
            core[c].step_execute(cache.resp[c], dram.resp_port[c], pre_if_empty[c], redir, redir_pc, halted_now);
            if (!halted_now) {
                core[c].step_fetch(pre_if_size[c]);
            }
            if (halted_now) {
                core[c].if_fifo.clear();
                core[c].split_valid = false;
                if (core[c].pending_fetch) core[c].pending_fetch_stale = true;
            } else if (redir) {
                core[c].apply_redirect(redir_pc);
            }
        }

        // 6. Snapshot pre-edge DRAM queue free slots, then advance DRAM command bus!
        int pre_dram_free = dram.free_slots();
        dram.tick_command_bus();

        // 7. Collect core data offers and route to Unmapped / Cache Ports / DRAM Ports 0 & 1, plus Cache Port 2!
        bool from_held[2] = {false, false};
        bool from_fifo[2] = {false, false};
        sim::CoreOffer coff[2];
        sim::DramReq direct_req[2];
        const sim::DramReq* dram_offer[3] = {nullptr, nullptr, nullptr};

        for (int c = 0; c < 2; ++c) {
            coff[c] = core[c].get_data_offer(pre_st_nonempty[c], pre_st_front[c], pre_rif[c], from_held[c], from_fifo[c]);
            if (coff[c].valid && coff[c].path == 2) {
                direct_req[c] = sim::DramReq{};
                direct_req[c].src = static_cast<uint8_t>(c);
                direct_req[c].paddr = coff[c].paddr;
                direct_req[c].is_write = coff[c].is_write;
                direct_req[c].is_burst = false;
                direct_req[c].mask = coff[c].mask;
                direct_req[c].data[0] = coff[c].data;
                dram_offer[c] = &direct_req[c];
            }
        }
        if (p2_has_req) {
            dram_offer[2] = &p2_req;
        }

        bool dram_acc[3] = {false, false, false};
        dram.admit_ports(dram_offer, dram_acc, pre_dram_free);
        if (dram_acc[2]) {
            cache.on_port2_accepted(dram, p2_is_wb);
        }

        for (int c = 0; c < 2; ++c) {
            if (!coff[c].valid) continue;
            bool accepted = false;
            if (coff[c].path == 0) {
                accepted = true; // unmapped always accepted
            } else if (coff[c].path == 1) {
                if (!cache.port[c].valid) {
                    cache.port[c] = sim::CachePortSlot{true, coff[c].is_write, false, coff[c].paddr, coff[c].mask, coff[c].data};
                    accepted = true;
                }
            } else {
                accepted = dram_acc[c];
            }
            // Note: if held_store was accepted, we ALSO must pop the front of store_fifo!
            if (accepted && from_held[c]) {
                core[c].held_store_valid = false;
                if (!core[c].store_fifo.empty()) core[c].store_fifo.pop_front();
                if (coff[c].path == 1) core[c].cached_wr_resp_pending = true;
            } else {
                core[c].complete_data_offer(coff[c], from_held[c], from_fifo[c], accepted);
            }
        }

        // 8. Check normal completion or cycle limit
        if (core[0].is_halted_and_drained() && core[1].is_halted_and_drained() &&
            cache.is_idle_for_done() && dram.is_idle_for_done()) {
            done = true;
            running = false;
            return;
        }
        if (cycle >= sim::MAX_CYCLES) {
            timeout = true;
            done = true;
            running = false;
            return;
        }
    }
};
