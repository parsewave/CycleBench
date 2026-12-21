#include "device_vp.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

namespace {

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;

// ---------------- CRC-32 (reflected 0xEDB88320) ----------------
u32 crc32_bytes(const u8* data, size_t len) {
    u32 acc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        acc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            if (acc & 1u) acc = (acc >> 1) ^ 0xEDB88320u;
            else acc >>= 1;
        }
    }
    return acc ^ 0xFFFFFFFFu;
}

u32 reg_digest(const std::array<u32, 16>& regs, u32 next_pc) {
    u8 buf[60];
    for (int r = 1; r <= 14; ++r) {
        u32 v = regs[r];
        buf[(r - 1) * 4 + 0] = static_cast<u8>(v & 0xFFu);
        buf[(r - 1) * 4 + 1] = static_cast<u8>((v >> 8) & 0xFFu);
        buf[(r - 1) * 4 + 2] = static_cast<u8>((v >> 16) & 0xFFu);
        buf[(r - 1) * 4 + 3] = static_cast<u8>((v >> 24) & 0xFFu);
    }
    u32 pc10 = next_pc & 0x3FFu;
    buf[56] = static_cast<u8>(pc10 & 0xFFu);
    buf[57] = static_cast<u8>((pc10 >> 8) & 0xFFu);
    buf[58] = static_cast<u8>((pc10 >> 16) & 0xFFu);
    buf[59] = static_cast<u8>((pc10 >> 24) & 0xFFu);
    return crc32_bytes(buf, 60);
}

// ---------------- ISA Opcodes ----------------
enum Opcode : u8 {
    OP_ADD = 0x00, OP_SUB = 0x01, OP_AND = 0x02, OP_OR = 0x03,
    OP_XOR = 0x04, OP_SLT = 0x05, OP_SHADD = 0x06, OP_ROTXOR = 0x07,
    OP_MUL16 = 0x08, OP_SRLV = 0x09, OP_DIVU = 0x0A, OP_REMU = 0x0B,
    OP_ADDI = 0x0C, OP_LDW = 0x0D, OP_LDH = 0x0E, OP_LRW = 0x0F,
    OP_LUI = 0x10, OP_STW = 0x11, OP_STH = 0x12, OP_FENCE = 0x13,
    OP_SCW = 0x14, OP_BEQ = 0x15, OP_BNE = 0x16, OP_BLTU = 0x17,
    OP_JMP = 0x18, OP_CALL = 0x19, OP_RET = 0x1A
};

inline i32 sext12(u32 v) {
    u32 x = v & 0xFFFu;
    return (x & 0x800u) ? static_cast<i32>(x | 0xFFFFF000u) : static_cast<i32>(x);
}

inline int msb32(u32 v) {
    int r = 0;
    while (v >>= 1) ++r;
    return r;
}

inline int div_iters(u32 x, u32 y) {
    if (y == 0 || x < y) return 0;
    return ((msb32(x) - msb32(y)) >> 1) + 1;
}

inline bool is_ex2_op(u8 op) {
    return op == OP_SHADD || op == OP_ROTXOR || op == OP_MUL16 || op == OP_SRLV;
}
inline bool is_div_op(u8 op) { return op == OP_DIVU || op == OP_REMU; }
inline bool is_load_op(u8 op) { return op == OP_LDW || op == OP_LDH || op == OP_LRW; }
inline bool is_store_op(u8 op) { return op == OP_STW || op == OP_STH; }
inline bool is_mem_op(u8 op) { return is_load_op(op) || is_store_op(op) || op == OP_FENCE || op == OP_SCW; }
inline bool is_cond_br(u8 op) { return op == OP_BEQ || op == OP_BNE || op == OP_BLTU; }
inline bool is_ctrl_op(u8 op) { return op >= OP_BEQ && op <= OP_RET; }

// ---------------- Branch Predictor ----------------
enum BtbType : u8 { BTB_BR = 0, BTB_JMP = 1, BTB_CALL = 2, BTB_RET = 3 };

struct BtbEntry {
    bool valid = false;
    u8 tag = 0;      // PC[9:4]
    u16 target = 0;  // 10-bit
    u8 type = 0;     // 2-bit BtbType
};

struct RasSnapshot {
    std::array<u16, 4> stack{};
    u8 top = 0;
    u8 depth = 0;
};

struct BranchPred {
    u8 gh = 0; // 8-bit speculative global branch history
    std::array<u8, 64> bimodal{};
    std::array<u8, 256> gshare{};
    std::array<u8, 64> chooser{};
    std::array<BtbEntry, 16> btb{};
    RasSnapshot ras{};

    void reset() {
        gh = 0;
        bimodal.fill(1);
        gshare.fill(1);
        chooser.fill(2);
        for (auto& e : btb) e = BtbEntry{};
        ras = RasSnapshot{};
    }

    u8 predict_dir(u16 pc, u8 h, bool& bim_p, bool& gsh_p) const {
        bim_p = bimodal[pc & 63u] >= 2;
        gsh_p = gshare[(pc & 255u) ^ h] >= 2;
        bool use_gsh = chooser[h & 63u] >= 2;
        return use_gsh ? (gsh_p ? 1 : 0) : (bim_p ? 1 : 0);
    }
};

// ---------------- Pipeline Instruction Packet ----------------
struct PipeInsn {
    bool valid = false;
    bool loaded = true;
    u16 pc = 0;
    u32 word = 0;
    u8 op = 0;
    u8 rd = 0; // architectural dest (0 if none or r0/r15)
    u8 ra = 0;
    u8 rb = 0;
    i32 imm = 0;
    u16 target = 0;
    bool uses_a = false;
    bool uses_b = false;

    // Prediction snapshot (captured at Fetch)
    bool pred_taken = false;
    u16 pred_target = 0;
    u8 snap_gh = 0;
    RasSnapshot snap_ras{};

    // Execution / Memory state
    u32 val_a = 0;
    u32 val_b = 0;
    u32 result = 0;
    bool result_ready = false;
    u16 eff_addr = 0;
    u16 next_pc = 0;
    bool div_sent = false;
    bool div_done = false;
    bool mem_sent = false;
    bool mem_done = false;
};

// ---------------- Interconnect Messages ----------------
// Ports: 0=Core0, 1=Core1, 2=Core2, 3=Directory
// VCs:   0=Requests, 1=Forwards/Invalidations, 2=Responses
enum MsgKind : u8 {
    MSG_NONE = 0,
    // VC0 (Core -> Dir)
    MSG_GETS,
    MSG_GETM,
    MSG_UPGRADE,
    MSG_PREFETCH,
    MSG_LRW_REG,
    MSG_WB,
    // VC1 (Dir -> Core)
    MSG_FWD_GETS,
    MSG_FWD_GETM,
    MSG_INV,
    MSG_INCL_INV,
    // VC2 (Dir <-> Core)
    MSG_DATA_E,
    MSG_DATA_S,
    MSG_DATA_M,
    MSG_UPG_OK,
    MSG_SCW_OK,
    MSG_SCW_FAIL,
    MSG_WB_ACK,
    MSG_FWD_ACK,       // peer -> dir clean ack (or silent evict)
    MSG_FWD_DATA,      // peer -> dir dirty data
    MSG_INV_ACK,       // peer -> dir inv ack (with optional dirty data for incl_inv)
};

using LineData = std::array<u8, 16>;

struct NetMsg {
    MsgKind kind = MSG_NONE;
    u8 src = 0;
    u8 dst = 0;
    u8 vc = 0;
    u16 line = 0;         // 12-bit line index (addr >> 4)
    bool is_lrw = false;
    bool is_scw = false;
    bool is_pf = false;
    bool dirty = false;
    bool silent_evict = false;
    u8 dir_rec = 0;       // directory miss record index (0..3)
    LineData data{};
};

struct Fabric {
    // Depth-2 queue per (src, dst, vc)
    std::deque<NetMsg> sq[4][4][3];
    // 12 receive FIFOs: [dst][vc], depth 2, 2 credits each (double-buffered via next_rx)
    std::deque<NetMsg> rx[4][3];
    std::deque<NetMsg> next_rx[4][3];
    int credits[4][3]{};
    u8 dst_cursor[4]{};
    // Per-tick 1-message-per-source limit
    bool src_offered[4]{};

    void reset() {
        for (int s = 0; s < 4; ++s) {
            src_offered[s] = false;
            dst_cursor[s] = 0;
            for (int d = 0; d < 4; ++d)
                for (int v = 0; v < 3; ++v) sq[s][d][v].clear();
            for (int v = 0; v < 3; ++v) {
                rx[s][v].clear();
                next_rx[s][v].clear();
                credits[s][v] = 2;
            }
        }
    }

    bool can_offer(u8 src, u8 dst, u8 vc) const {
        return !src_offered[src] && sq[src][dst][vc].size() < 2;
    }

    bool offer(const NetMsg& m) {
        if (!can_offer(m.src, m.dst, m.vc)) return false;
        sq[m.src][m.dst][m.vc].push_back(m);
        src_offered[m.src] = true;
        return true;
    }

    bool rx_has(u8 dst, u8 vc) const { return !rx[dst][vc].empty(); }
    const NetMsg& rx_front(u8 dst, u8 vc) const { return rx[dst][vc].front(); }
    NetMsg rx_pop(u8 dst, u8 vc) {
        NetMsg m = rx[dst][vc].front();
        rx[dst][vc].pop_front();
        if (credits[dst][vc] < 2) ++credits[dst][vc];
        return m;
    }

    // Advance fabric by 1 tick: reads existing sq (from prior ticks) -> writes next_rx
    void step() {
        for (int d = 0; d < 4; ++d) {
            bool delivered = false;
            for (int vc = 2; vc >= 0 && !delivered; --vc) {
                if (credits[d][vc] <= 0) continue;
                for (int k = 0; k < 4; ++k) {
                    int s = (dst_cursor[d] + k) % 4;
                    if (!sq[s][d][vc].empty()) {
                        NetMsg m = sq[s][d][vc].front();
                        sq[s][d][vc].pop_front();
                        next_rx[d][vc].push_back(m);
                        --credits[d][vc];
                        dst_cursor[d] = static_cast<u8>((s + 1) % 4);
                        delivered = true;
                        break;
                    }
                }
            }
        }
    }

    void commit() {
        for (int s = 0; s < 4; ++s) {
            src_offered[s] = false;
            for (int v = 0; v < 3; ++v) {
                while (!next_rx[s][v].empty()) {
                    rx[s][v].push_back(next_rx[s][v].front());
                    next_rx[s][v].pop_front();
                }
            }
        }
    }
};

// ---------------- LSU / Store Buffer / Private L1 / Prefetcher ----------------
enum L1State : u8 { L1_I = 0, L1_S = 1, L1_E = 2, L1_M = 3 };

struct L1Way {
    L1State state = L1_I;
    u8 tag = 0;        // addr[15:8]
    u8 rrpv = 3;       // 2-bit SRRIP
    bool pf_untested = false; // prefetch-use flag (true = prefetched & not yet demand-used)
    LineData data{};
};

struct SbEntry {
    u16 addr = 0;      // word-aligned byte address
    u32 data = 0;      // positioned word data
    u8 mask = 0;       // 4-bit byte enable
};

struct LsuReq {
    u8 op = 0;
    u16 addr = 0;
    u32 store_val = 0;
};

struct StrideEntry {
    bool valid = false;
    u16 line = 0;      // 12-bit line
    int8_t stride = 0; // signed 4-bit [-4..+4]
    u8 conf = 0;       // 2-bit 0..3
    u8 lru = 0;        // 2-bit 0..3 (3 = MRU, 0 = LRU)
};

struct Prefetcher {
    std::array<StrideEntry, 4> table{};
    bool pf_active = false;
    u16 pf_line = 0;
    bool pf_merged = false; // demand merged into active prefetch

    bool pend2_valid = false;
    u16 pend2_line = 0;

    // 16-prefetch accuracy window
    std::array<u8, 16> acc_win{};
    u8 acc_pos = 0;
    u8 acc_issued = 0;
    u8 acc_used_cnt = 0;
    u8 degree = 1;     // 0, 1, or 2
    u8 cooldown = 0;   // 5-bit timer

    void reset() {
        for (auto& e : table) e = StrideEntry{};
        pf_active = false;
        pf_line = 0;
        pf_merged = false;
        pend2_valid = false;
        pend2_line = 0;
        acc_win.fill(0);
        acc_pos = 0;
        acc_issued = 0;
        acc_used_cnt = 0;
        degree = 1;
        cooldown = 0;
    }

    void touch_lru(int hit_idx) {
        u8 old = table[hit_idx].lru;
        for (int i = 0; i < 4; ++i) {
            if (table[i].valid && table[i].lru > old) --table[i].lru;
        }
        table[hit_idx].lru = 3;
    }

    void record_issue() {
        if (acc_issued < 16) {
            acc_win[acc_pos] = 0;
            acc_pos = static_cast<u8>((acc_pos + 1) & 15u);
            ++acc_issued;
        } else {
            if (acc_win[acc_pos]) --acc_used_cnt;
            acc_win[acc_pos] = 0;
            acc_pos = static_cast<u8>((acc_pos + 1) & 15u);
        }
        if (acc_issued == 16) {
            // Re-evaluate degree regime at window full
            if (acc_used_cnt >= 10) {
                degree = 2;
            } else if (acc_used_cnt <= 3) {
                degree = 1;
                cooldown = 26; // 5-bit cooldown
                // Reset window after cooldown trigger? Keep rolling or reset:
                acc_win.fill(0);
                acc_pos = 0;
                acc_issued = 0;
                acc_used_cnt = 0;
            } else {
                degree = 1;
            }
        }
    }

    void record_use() {
        // Mark the most recent unmarked slot in window as used
        if (acc_used_cnt < acc_issued) {
            // Find an unmarked slot among issued entries
            for (int k = 1; k <= acc_issued; ++k) {
                int idx = (acc_pos - k) & 15;
                if (acc_win[idx] == 0) {
                    acc_win[idx] = 1;
                    ++acc_used_cnt;
                    break;
                }
            }
        }
        if (acc_issued == 16 && acc_used_cnt >= 10) degree = 2;
    }

    // Train on non-atomic demand miss; optionally returns (pf1_valid, pf1_line, pf2_valid, pf2_line)
    void train(u16 miss_line, bool& emit1, u16& line1, bool& emit2, u16& line2) {
        emit1 = false; emit2 = false;
        int best = -1;
        int best_dist = 999;
        for (int i = 0; i < 4; ++i) {
            if (!table[i].valid) continue;
            int d = static_cast<int>(miss_line) - static_cast<int>(table[i].line);
            if (d == 0) continue;
            if (d >= -4 && d <= 4) {
                if (table[i].stride == d && table[i].conf > 0) {
                    best = i;
                    break;
                }
                int ad = d < 0 ? -d : d;
                if (ad < best_dist) {
                    best_dist = ad;
                    best = i;
                }
            }
        }
        if (best >= 0) {
            auto& e = table[best];
            int d = static_cast<int>(miss_line) - static_cast<int>(e.line);
            if (e.stride == d && d != 0) {
                if (e.conf < 3) ++e.conf;
            } else {
                e.stride = static_cast<int8_t>(d);
                e.conf = 1;
            }
            e.line = miss_line;
            touch_lru(best);
            if (e.conf >= 2 && cooldown == 0 && e.stride != 0) {
                int t1 = static_cast<int>(miss_line) + e.stride;
                if (t1 >= 0 && t1 < 4096) {
                    emit1 = true;
                    line1 = static_cast<u16>(t1);
                    if (degree >= 2) {
                        int t2 = t1 + e.stride;
                        if (t2 >= 0 && t2 < 4096) {
                            emit2 = true;
                            line2 = static_cast<u16>(t2);
                        }
                    }
                }
            }
        } else {
            // Allocate LRU / invalid entry
            int vic = -1;
            for (int i = 0; i < 4; ++i) {
                if (!table[i].valid) { vic = i; break; }
            }
            if (vic < 0) {
                for (int i = 0; i < 4; ++i) {
                    if (table[i].lru == 0) { vic = i; break; }
                }
                if (vic < 0) vic = 0;
            }
            table[vic].valid = true;
            table[vic].line = miss_line;
            table[vic].stride = 0;
            table[vic].conf = 0;
            table[vic].lru = 0;
            touch_lru(vic);
        }
    }
};

struct DirtyVictimLatch {
    bool valid = false;
    bool wb_sent = false;
    u16 line = 0;
    LineData data{};
};

struct L1DemandMshr {
    bool active = false;
    bool req_sent = false;
    bool is_store_drain = false;
    bool is_lrw = false;
    bool is_scw = false;
    bool is_upgrade = false;
    u16 line = 0;
    u16 addr = 0;
    u8 op = 0;
    u32 store_val = 0;
};

struct Core {
    u8 id = 0;
    std::array<u32, 16> regs{};
    u16 fetch_pc = 0;
    u16 arch_pc = 0;
    bool active = true;
    u32 retired = 0;
    u32 last_ckpt_tick = 0;
    u32 total_ticks = 0;

    // Pipeline registers
    PipeInsn D{}, E{}, M{}, W{};
    BranchPred bp{};

    // Divider interface
    bool div_resp_ready = false;
    u32 div_resp_val = 0;

    // LSU skid buffer (depth 2) + response latch back to M (double-buffered)
    std::deque<LsuReq> skid;
    std::deque<LsuReq> next_skid;
    bool lsu_resp_valid = false;
    u32 lsu_resp_val = 0;
    bool next_lsu_resp_valid = false;
    u32 next_lsu_resp_val = 0;

    // Store buffer (6 entries, age-ordered: front = oldest, back = youngest)
    std::deque<SbEntry> sb;
    bool sb_urgent = false;

    // Private L1 cache (16 sets x 4 ways)
    L1Way sets[16][4]{};
    L1DemandMshr mshr{};
    DirtyVictimLatch vlat{};
    Prefetcher pf{};
    bool pf_req_queued = false; // prefetch MSHR waiting to send VC0

    // Local reservation + 4-bit fail counter + 6-bit backoff timer
    bool resv_valid = false;
    u16 resv_line = 0;
    u8 scw_fail_cnt = 0; // 4-bit 0..15
    u8 lrw_backoff = 0;  // 6-bit 0..63
    bool pend_lrw_reg = false;
    u16 pend_lrw_reg_line = 0;

    // Pending snoop response waiting for fabric VC2
    bool pend_snoop_resp = false;
    NetMsg snoop_resp_msg{};

    void reset(u8 cid) {
        id = cid;
        regs.fill(0);
        regs[15] = cid;
        fetch_pc = 0;
        arch_pc = 0;
        active = true;
        retired = 0;
        last_ckpt_tick = 0;
        total_ticks = 0;
        D = E = M = W = PipeInsn{};
        bp.reset();
        div_resp_ready = false;
        div_resp_val = 0;
        skid.clear();
        next_skid.clear();
        lsu_resp_valid = false;
        lsu_resp_val = 0;
        next_lsu_resp_valid = false;
        next_lsu_resp_val = 0;
        sb.clear();
        sb_urgent = false;
        for (int s = 0; s < 16; ++s)
            for (int w = 0; w < 4; ++w) sets[s][w] = L1Way{};
        mshr = L1DemandMshr{};
        vlat = DirtyVictimLatch{};
        pf.reset();
        pf_req_queued = false;
        resv_valid = false;
        resv_line = 0;
        scw_fail_cnt = 0;
        lrw_backoff = 0;
        pend_lrw_reg = false;
        pend_lrw_reg_line = 0;
        pend_snoop_resp = false;
        snoop_resp_msg = NetMsg{};
    }

    u32 read_reg(u8 r) const {
        if (r == 0) return 0;
        if (r == 15) return id;
        return regs[r];
    }

    int find_way(u16 line) const {
        u8 s = line & 15u;
        u8 t = (line >> 4) & 0xFFu;
        for (int w = 0; w < 4; ++w)
            if (sets[s][w].state != L1_I && sets[s][w].tag == t) return w;
        return -1;
    }

    int pick_victim(u8 s) {
        for (int w = 0; w < 4; ++w)
            if (sets[s][w].state == L1_I) return w;
        while (true) {
            for (int w = 0; w < 4; ++w)
                if (sets[s][w].rrpv == 3) return w;
            for (int w = 0; w < 4; ++w)
                if (sets[s][w].rrpv < 3) ++sets[s][w].rrpv;
        }
    }
};

// ---------------- Shared Divider ----------------
struct SharedDivider {
    bool req_valid[3]{};
    u32 req_x[3]{};
    u32 req_y[3]{};
    bool req_is_rem[3]{};
    int req_iters[3]{};

    u8 deficit[3]{}; // 6-bit 0..63
    u8 cursor = 0;
    bool busy = false;
    u8 owner = 0;
    int countdown = 0;
    int cur_S = 0;
    u32 active_res = 0;

    void reset() {
        for (int c = 0; c < 3; ++c) {
            req_valid[c] = false;
            req_x[c] = req_y[c] = 0;
            req_is_rem[c] = false;
            req_iters[c] = 0;
            deficit[c] = 0;
        }
        cursor = 0;
        busy = false;
        owner = 0;
        countdown = 0;
        cur_S = 0;
        active_res = 0;
    }

    void step(std::array<Core, 3>& cores) {
        if (busy && countdown == 0) {
            cores[owner].div_resp_ready = true;
            cores[owner].div_resp_val = active_res;
            busy = false;
        }
        if (!busy) {
            int best = -1;
            for (int k = 0; k < 3; ++k) {
                int c = (cursor + 1 + k) % 3;
                if (req_valid[c]) {
                    if (best < 0 || deficit[c] > deficit[best]) best = c;
                }
            }
            if (best >= 0) {
                owner = static_cast<u8>(best);
                cursor = owner;
                req_valid[owner] = false;
                u32 x = req_x[owner], y = req_y[owner];
                if (req_is_rem[owner]) active_res = (y == 0) ? x : (x % y);
                else active_res = (y == 0) ? 0xFFFFFFFFu : (x / y);
                cur_S = 3 + req_iters[owner];
                countdown = cur_S;
                busy = true;
            }
        }
        if (busy) {
            if (countdown < cur_S) {
                for (int c = 0; c < 3; ++c) {
                    if (req_valid[c] && deficit[c] < 63) ++deficit[c];
                }
                if (deficit[owner] > 0) --deficit[owner];
            }
            --countdown;
        }
    }
};

// ---------------- Shared L2, Directory, WBB, ECC Scrub ----------------
enum DirState : u8 { DIR_I = 0, DIR_U = 1, DIR_S = 2, DIR_E = 3 };

struct L2Way {
    bool valid = false;
    bool dirty = false;
    bool ref = false;
    DirState dstate = DIR_I;
    u8 tag = 0;      // addr[15:10] (6-bit)
    u8 sharers = 0;  // 3-bit mask
    u8 owner = 0;    // 2-bit
    u8 rrpv = 3;     // 2-bit
    bool pinned = false;
    LineData data{};
};

struct DirPending {
    bool valid = false;
    NetMsg msg{};
    u8 age = 0; // 5-bit 0..31
};

enum DirRecPhase : u8 {
    REC_IDLE = 0,
    REC_WAIT_VIC_INV,  // waiting for inclusive eviction inv acks
    REC_WAIT_DRAM,     // waiting for DRAM read
    REC_WAIT_PEERS,    // waiting for peer snoop / inv acks
    REC_WAIT_RESP_TX,  // ready to send response on VC2
};

struct DirMissRec {
    DirRecPhase phase = REC_IDLE;
    NetMsg req{};
    u16 line = 0;
    u8 set = 0;
    u8 way = 0;
    bool is_l2_miss = false;
    bool need_dram = false;
    bool dram_sent = false;
    bool dram_done = false;
    bool from_wbb = false;
    int l2_delay = 0;   // L2 service pipeline delay
    // Victim eviction tracking
    bool has_victim = false;
    u16 vic_line = 0;
    bool vic_dirty = false;
    int wbb_idx = -1;
    // Peer inv/fwd tracking
    u8 peers_to_send = 0;
    MsgKind peer_msg_kind = MSG_NONE;
    u8 pending_acks = 0;
    bool got_dirty_fwd = false;
    bool peer_silent_evict = false;
    LineData data{};
    MsgKind resp_kind = MSG_NONE;
};

struct WbbEntry {
    bool valid = false;
    bool ready = false; // false = reserved for returning owner data; true = data ready to write to DRAM
    bool sent = false;
    u16 line = 0;
    LineData data{};
};

struct DirResv {
    bool valid = false;
    u16 line = 0;
    u8 starv = 0;       // 4-bit 0..15
    u8 lease = 0;       // 5-bit 0..31
};

// ---------------- Shared Memory Controller & 4-Bank Open-Row DRAM ----------------
struct McReq {
    bool is_write = false;
    u8 core = 0;        // 0..2, or 3 for WBB write
    u8 dir_rec = 0;     // miss record index or WBB index
    u16 line = 0;
    LineData data{};
    bool marked = false;
    u64 seq = 0;
};

struct McResp {
    bool is_write_ack = false;
    u8 dir_rec = 0;
    u16 line = 0;
    LineData data{};
    int ready_in = 0;   // remaining cycles until data arrives at resp FIFO
};

struct DramBank {
    bool row_open = false;
    u8 open_row = 0;    // 6-bit row [15:10]
    int cmd_timer = 0;  // 5-bit command timer until next command allowed on this bank
    int ras_timer = 0;  // min ACT->PRE timer
    int rtp_timer = 0;  // min RD->PRE timer
    int wr_timer  = 0;  // min WR->PRE timer
    bool refreshing = false;
    bool ref_need_ref = false; // after PRE finishes, issue REF
};

struct MemCtrl {
    // 2-entry req skid -> 6-entry marked batching queue (double-buffered ingress)
    std::deque<McReq> req_skid;
    std::deque<McReq> next_req_skid;
    std::vector<McReq> queue;
    // 8-entry resp FIFO -> 2-entry resp skid back to L2 (double-buffered egress)
    std::deque<McResp> in_flight;
    std::deque<McResp> resp_fifo;
    std::deque<McResp> resp_skid;
    std::deque<McResp> next_resp_skid;

    // 4 banks
    DramBank banks[4]{};
    // Shared data bus
    int bus_dir = 0;       // 0=none, 1=read, 2=write
    int bus_busy = 0;      // cycles remaining on data bus burst
    int turn_timer = 0;    // 4-bit turnaround timer (RTW / WTR)
    // Activation history (4 timestamps for tFAW)
    std::array<u64, 4> act_hist{};
    u8 act_cnt = 0;

    // Batching & write drain
    u8 bank_cursor = 0;
    u8 batch_load[4]{};
    bool write_drain = false;
    u64 next_seq = 1;

    // Staggered refresh: 8-bit timer (tREFI = 128), rotating bank ptr, 4x 3-bit postponement debt
    u8 ref_timer = 0;
    u8 ref_bank_ptr = 0;
    u8 ref_debt[4]{};

    // DRAM timing constants (derived directly from probes!)
    static constexpr int tRCD = 5;
    static constexpr int tRP  = 5;
    static constexpr int tCCD = 4;
    static constexpr int tRTP = 4;
    static constexpr int tRAS = 9;
    static constexpr int tWR  = 5;
    static constexpr int tRRD = 2;
    static constexpr int tFAW = 16;
    static constexpr int tRFC = 13;
    static constexpr int tREFI = 128;
    static constexpr int tCAS = 7; // RD cmd -> resp FIFO (matches row-hit=20!)
    static constexpr int tRTW = 3;
    static constexpr int tWTR = 5;

    int rrd_timer = 0;

    void reset() {
        req_skid.clear();
        next_req_skid.clear();
        queue.clear();
        in_flight.clear();
        resp_fifo.clear();
        resp_skid.clear();
        next_resp_skid.clear();
        for (int b = 0; b < 4; ++b) {
            banks[b] = DramBank{};
            ref_debt[b] = 0;
        }
        bus_dir = 0;
        bus_busy = 0;
        turn_timer = 0;
        act_hist.fill(0);
        act_cnt = 0;
        bank_cursor = 0;
        for (int c = 0; c < 4; ++c) batch_load[c] = 0;
        write_drain = false;
        next_seq = 1;
        ref_timer = 0;
        ref_bank_ptr = 0;
        rrd_timer = 0;
    }

    bool can_accept_req() const { return req_skid.size() + next_req_skid.size() < 2; }
    void push_req(McReq r) {
        r.seq = next_seq++;
        next_req_skid.push_back(r);
    }

    void commit() {
        while (!next_req_skid.empty()) {
            req_skid.push_back(next_req_skid.front());
            next_req_skid.pop_front();
        }
        while (!next_resp_skid.empty()) {
            resp_skid.push_back(next_resp_skid.front());
            next_resp_skid.pop_front();
        }
    }

    bool can_act(u64 tick) const {
        if (rrd_timer > 0) return false;
        if (act_cnt >= 4) {
            if (tick < act_hist[0] + tFAW) return false;
        }
        return true;
    }

    void record_act(u64 tick) {
        if (act_cnt < 4) {
            act_hist[act_cnt++] = tick;
        } else {
            act_hist[0] = act_hist[1];
            act_hist[1] = act_hist[2];
            act_hist[2] = act_hist[3];
            act_hist[3] = tick;
        }
        rrd_timer = tRRD;
    }

    void step(u64 tick, std::array<u8, 65536>& dram) {
        // Strict reverse internal dataflow order (so each buffer hop is 1 clock tick!):
        // 1. Move resp_fifo -> next_resp_skid (committed for Dir on next tick)
        if (!resp_fifo.empty() && resp_skid.size() + next_resp_skid.size() < 2) {
            next_resp_skid.push_back(resp_fifo.front());
            resp_fifo.pop_front();
        }
        // 2. Advance in_flight DRAM reads/writes -> resp_fifo
        for (auto it = in_flight.begin(); it != in_flight.end(); ) {
            if (it->ready_in > 0) --it->ready_in;
            if (it->ready_in == 0 && resp_fifo.size() < 8) {
                resp_fifo.push_back(*it);
                it = in_flight.erase(it);
            } else {
                ++it;
            }
        }

        // 3. Refresh timer (fires at tick 128, 256, 384, ...)
        ++ref_timer;
        if (ref_timer == tREFI) {
            ref_timer = 0;
            u8 b = ref_bank_ptr;
            if (ref_debt[b] < 7) ++ref_debt[b];
            ref_bank_ptr = static_cast<u8>((ref_bank_ptr + 1) & 3u);
        }

        // 4. Snapshot bank idle state BEFORE decrementing timers (opportunistic refresh requires bank idle at tick start)
        bool bank_idle_at_start[4]{};
        for (int b = 0; b < 4; ++b) {
            bank_idle_at_start[b] = !banks[b].refreshing && banks[b].cmd_timer == 0
                                 && banks[b].ras_timer == 0 && banks[b].rtp_timer == 0 && banks[b].wr_timer == 0;
        }
        // Decrement bank & bus timers
        if (rrd_timer > 0) --rrd_timer;
        if (bus_busy > 0) --bus_busy;
        if (turn_timer > 0) --turn_timer;
        for (int b = 0; b < 4; ++b) {
            if (banks[b].cmd_timer > 0) --banks[b].cmd_timer;
            if (banks[b].ras_timer > 0) --banks[b].ras_timer;
            if (banks[b].rtp_timer > 0) --banks[b].rtp_timer;
            if (banks[b].wr_timer  > 0) --banks[b].wr_timer;
            if (banks[b].refreshing && banks[b].cmd_timer == 0 && !banks[b].ref_need_ref) {
                banks[b].refreshing = false;
            }
        }

        // 5. Batch marking on EXISTING queue entries (track previously-marked before forming new batch)
        bool any_marked = false;
        int wr_cnt = 0;
        for (const auto& q : queue) {
            if (q.marked) any_marked = true;
            if (q.is_write) ++wr_cnt;
        }
        bool forming_new_batch = (!any_marked && !queue.empty());
        if (forming_new_batch) {
            for (int c = 0; c < 4; ++c) batch_load[c] = 0;
            for (auto& q : queue) {
                q.marked = true;
                if (!q.is_write) ++batch_load[q.core];
            }
        }
        // Write drain hysteresis on MC queue
        if (wr_cnt >= 3) write_drain = true;
        else if (wr_cnt == 0) write_drain = false;

        // 6. Single command port arbitration (operates on EXISTING queue entries!)
        //    Priority A: Continue pending REF after PRE for a refreshing bank
        bool cmd_issued = false;
        for (int k = 0; k < 4 && !cmd_issued; ++k) {
            int b = (bank_cursor + k) % 4;
            if (banks[b].ref_need_ref && banks[b].cmd_timer == 0) {
                banks[b].ref_need_ref = false;
                banks[b].cmd_timer = tRFC;
                cmd_issued = true;
                bank_cursor = static_cast<u8>((b + 1) & 3u);
            }
        }

        //    Priority B: Urgent refresh (debt >= 4) blocks all demand commands
        for (int k = 0; k < 4 && !cmd_issued; ++k) {
            int b = (bank_cursor + k) % 4;
            if (ref_debt[b] < 4 || banks[b].refreshing || banks[b].cmd_timer > 0) continue;
            if (banks[b].ras_timer > 0 || banks[b].rtp_timer > 0 || banks[b].wr_timer > 0) continue;
            --ref_debt[b];
            banks[b].refreshing = true;
            if (banks[b].row_open) {
                banks[b].row_open = false;
                banks[b].cmd_timer = tRP;
                banks[b].ref_need_ref = true;
            } else {
                banks[b].cmd_timer = tRFC;
                banks[b].ref_need_ref = false;
            }
            cmd_issued = true;
            bank_cursor = static_cast<u8>((b + 1) & 3u);
        }

        //    Priority C: Schedule a DRAM command (RD/WR row-hit, ACT closed, or PRE conflict)
        //    Note: A bank with pending refresh debt > 0 yields its own new (not-previously-marked) requests
        //    so its refresh can run, while other banks' demand commands & already-marked requests proceed!
        if (!cmd_issued && !queue.empty()) {
            auto is_row_hit = [&](const McReq& r) {
                u8 b = r.line & 3u;
                u8 row = (r.line >> 6) & 0x3Fu;
                return banks[b].row_open && banks[b].open_row == row;
            };
            auto can_issue_cmd = [&](const McReq& r) -> int {
                u8 b = r.line & 3u;
                u8 row = (r.line >> 6) & 0x3Fu;
                const auto& bk = banks[b];
                if (bk.refreshing || bk.cmd_timer > 0) return 0;
                bool was_marked = r.marked && !forming_new_batch;
                if (ref_debt[b] > 0 && !was_marked) return 0;
                if (bk.row_open && bk.open_row == row) {
                    int want_dir = r.is_write ? 2 : 1;
                    if (bus_busy > 0) return 0;
                    if (bus_dir != 0 && bus_dir != want_dir && turn_timer > 0) return 0;
                    return 1;
                }
                if (!bk.row_open) {
                    if (!can_act(tick)) return 0;
                    return 2;
                }
                if (bk.ras_timer > 0 || bk.rtp_timer > 0 || bk.wr_timer > 0) return 0;
                return 3;
            };

            int best_idx = -1;
            int best_cmd = 0;
            for (int i = 0; i < static_cast<int>(queue.size()); ++i) {
                const auto& q = queue[i];
                int cmd = can_issue_cmd(q);
                if (cmd == 0) continue;
                if (cmd == 3) {
                    u8 b = q.line & 3u;
                    bool other_hit = false;
                    for (int j = 0; j < static_cast<int>(queue.size()); ++j) {
                        if (j != i && (queue[j].line & 3u) == b && is_row_hit(queue[j])) {
                            if (queue[j].is_write == write_drain || !write_drain) {
                                other_hit = true;
                                break;
                            }
                        }
                    }
                    if (other_hit) continue;
                }
                if (best_idx < 0) {
                    best_idx = i; best_cmd = cmd;
                } else {
                    const auto& bq = queue[best_idx];
                    auto rank = [&](const McReq& r, int c_type) {
                        int mk = r.marked ? 1 : 0;
                        int wd = (write_drain ? (r.is_write ? 1 : 0) : (r.is_write ? 0 : 1));
                        int rh = (c_type == 1) ? 1 : 0;
                        int bl = -(static_cast<int>(batch_load[r.core]));
                        int ct = (c_type == 1) ? 2 : ((c_type == 2) ? 1 : 0);
                        int bo = -((static_cast<int>(r.line & 3u) - static_cast<int>(bank_cursor) + 4) & 3);
                        return std::make_tuple(mk, wd, rh, bl, ct, bo, -static_cast<int64_t>(r.seq));
                    };
                    if (rank(q, cmd) > rank(bq, best_cmd)) {
                        best_idx = i; best_cmd = cmd;
                    }
                }
            }

            if (best_idx >= 0) {
                McReq q = queue[best_idx];
                u8 b = q.line & 3u;
                u8 row = (q.line >> 6) & 0x3Fu;
                auto& bk = banks[b];
                if (best_cmd == 1) {
                    if (q.is_write) {
                        std::memcpy(&dram[q.line * 16u], q.data.data(), 16);
                        bus_dir = 2;
                        bus_busy = tCCD;
                        turn_timer = tCCD + tWTR;
                        bk.wr_timer = tWR;
                        McResp resp{};
                        resp.is_write_ack = true;
                        resp.dir_rec = q.dir_rec;
                        resp.line = q.line;
                        resp.ready_in = 1;
                        in_flight.push_back(resp);
                    } else {
                        McResp resp{};
                        resp.is_write_ack = false;
                        resp.dir_rec = q.dir_rec;
                        resp.line = q.line;
                        std::memcpy(resp.data.data(), &dram[q.line * 16u], 16);
                        resp.ready_in = tCAS;
                        in_flight.push_back(resp);
                        bus_dir = 1;
                        bus_busy = tCCD;
                        turn_timer = tCCD + tRTW;
                        bk.rtp_timer = tRTP;
                        if (q.marked && batch_load[q.core] > 0) --batch_load[q.core];
                    }
                    queue.erase(queue.begin() + best_idx);
                    bank_cursor = static_cast<u8>((b + 1) & 3u);
                } else if (best_cmd == 2) {
                    bk.row_open = true;
                    bk.open_row = row;
                    bk.cmd_timer = tRCD;
                    bk.ras_timer = tRAS;
                    record_act(tick);
                    bank_cursor = static_cast<u8>((b + 1) & 3u);
                } else if (best_cmd == 3) {
                    bk.row_open = false;
                    bk.cmd_timer = tRP;
                    bank_cursor = static_cast<u8>((b + 1) & 3u);
                }
                cmd_issued = true;
            }
        }

        //    Priority D: Opportunistic refresh (debt >= 1) when command port is free
        for (int k = 0; k < 4 && !cmd_issued; ++k) {
            int b = (bank_cursor + k) % 4;
            if (ref_debt[b] < 1 || !bank_idle_at_start[b]) continue;
            bool b_marked = false;
            for (const auto& q : queue) {
                if (static_cast<int>(q.line & 3u) == b && q.marked && !forming_new_batch) {
                    b_marked = true;
                    break;
                }
            }
            if (b_marked) continue;
            --ref_debt[b];
            banks[b].refreshing = true;
            if (banks[b].row_open) {
                banks[b].row_open = false;
                banks[b].cmd_timer = tRP;
                banks[b].ref_need_ref = true;
            } else {
                banks[b].cmd_timer = tRFC;
                banks[b].ref_need_ref = false;
            }
            cmd_issued = true;
            bank_cursor = static_cast<u8>((b + 1) & 3u);
        }

        // 7. Move req_skid -> 6-entry queue (for scheduling on NEXT tick!)
        if (!req_skid.empty() && queue.size() < 6) {
            queue.push_back(req_skid.front());
            req_skid.pop_front();
        }
    }
};

// ---------------- Directory + Inclusive Shared L2 + WBB + ECC Scrub ----------------
struct Directory {
    L2Way sets[64][4]{};
    u16 psel = 512;       // 10-bit 0..1023 (>=512 SRRIP, <512 BRRIP)
    u8 bim_cnt = 0;       // bimodal insertion counter (1 in 32 inserts RRPV=2)

    DirPending pending[8]{};
    DirMissRec recs[4]{};
    WbbEntry wbb[4]{};
    bool wbb_draining = false;

    u8 deficit[3]{};      // 6-bit 0..63 per core
    u8 arb_cursor = 0;

    DirResv resv[3]{};    // 3 authoritative reservations + 4-bit starv + 5-bit lease

    // ECC scrub patrol: 7-bit timer (period 64), 3-bit pending count (0..7), set/way cursor
    u8 scrub_timer = 0;
    u8 scrub_pending = 0;
    u8 scrub_set = 0;
    u8 scrub_way = 0;
    static constexpr u8 SCRUB_PERIOD = 64;
    static constexpr u8 LEASE_DUR = 24;
    static constexpr u8 STARV_THRESH = 3;

    // Directory L2 service port busy counter (3 cycles per L2 hit/lookup matches P166 +3 spacing!)
    int l2_busy = 0;
    struct WbAckPend { u8 dst; u16 line; int delay; };
    std::deque<WbAckPend> wb_acks;

    void reset() {
        for (int s = 0; s < 64; ++s)
            for (int w = 0; w < 4; ++w) sets[s][w] = L2Way{};
        psel = 512;
        bim_cnt = 0;
        for (int i = 0; i < 8; ++i) pending[i] = DirPending{};
        for (int i = 0; i < 4; ++i) { recs[i] = DirMissRec{}; wbb[i] = WbbEntry{}; }
        wbb_draining = false;
        for (int c = 0; c < 3; ++c) { deficit[c] = 0; resv[c] = DirResv{}; }
        arb_cursor = 0;
        scrub_timer = 0;
        scrub_pending = 0;
        scrub_set = 0;
        scrub_way = 0;
        l2_busy = 0;
        wb_acks.clear();
    }

    static bool is_srrip_leader(u8 s) { return s < 32 && (s & 7u) == 0; }
    static bool is_brrip_leader(u8 s) { return s < 32 && (s & 7u) == 4; }

    u8 insertion_rrpv(u8 s) {
        bool use_brrip = false;
        if (is_srrip_leader(s)) use_brrip = false;
        else if (is_brrip_leader(s)) use_brrip = true;
        else use_brrip = (psel < 512);
        if (!use_brrip) return 2;
        u8 r = (bim_cnt == 0) ? 2 : 3;
        bim_cnt = static_cast<u8>((bim_cnt + 1) & 15u);
        return r;
    }

    void update_psel_on_miss(u8 s) {
        if (is_srrip_leader(s)) {
            if (psel > 0) --psel;
        } else if (is_brrip_leader(s)) {
            if (psel < 1023) ++psel;
        }
    }

    int find_way(u16 line) const {
        u8 s = line & 63u;
        u8 t = (line >> 6) & 0x3Fu;
        for (int w = 0; w < 4; ++w)
            if (sets[s][w].valid && sets[s][w].tag == t) return w;
        return -1;
    }

    int pick_victim(u8 s) {
        for (int w = 0; w < 4; ++w)
            if (!sets[s][w].valid && !sets[s][w].pinned) return w;
        for (int guard = 0; guard < 8; ++guard) {
            for (int w = 0; w < 4; ++w)
                if (!sets[s][w].pinned && sets[s][w].rrpv == 3) return w;
            for (int w = 0; w < 4; ++w)
                if (!sets[s][w].pinned && sets[s][w].rrpv < 3) ++sets[s][w].rrpv;
        }
        return -1; // all pinned
    }

    int free_rec_count() const {
        int n = 0;
        for (int i = 0; i < 4; ++i) if (recs[i].phase == REC_IDLE) ++n;
        return n;
    }

    int wbb_used_count() const {
        int n = 0;
        for (int i = 0; i < 4; ++i) if (wbb[i].valid) ++n;
        return n;
    }

    int alloc_wbb(u16 line, bool ready, const LineData& data) {
        for (int i = 0; i < 4; ++i) {
            if (!wbb[i].valid) {
                wbb[i].valid = true;
                wbb[i].ready = ready;
                wbb[i].sent = false;
                wbb[i].line = line;
                if (ready) wbb[i].data = data;
                return i;
            }
        }
        return -1;
    }

    int find_wbb(u16 line) const {
        for (int i = 0; i < 4; ++i)
            if (wbb[i].valid && wbb[i].line == line) return i;
        return -1;
    }

    bool line_in_active_rec(u16 line) const {
        for (int i = 0; i < 4; ++i) {
            if (recs[i].phase != REC_IDLE) {
                if (recs[i].line == line) return true;
                if (recs[i].has_victim && recs[i].vic_line == line) return true;
            }
        }
        return false;
    }

    bool lease_blocks(u8 req_core, u16 line) const {
        for (int c = 0; c < 3; ++c) {
            if (c != req_core && resv[c].valid && resv[c].line == line && resv[c].lease > 0)
                return true;
        }
        return false;
    }

    void break_resv(u16 line, int except_core) {
        for (int c = 0; c < 3; ++c) {
            if (c == except_core) continue;
            if (resv[c].valid && resv[c].line == line) {
                resv[c].valid = false;
                resv[c].lease = 0;
                if (resv[c].starv < 15) ++resv[c].starv;
            }
        }
    }

    void register_lrw(u8 c, u16 line) {
        resv[c].valid = true;
        resv[c].line = line;
        if (resv[c].starv >= STARV_THRESH) {
            resv[c].lease = LEASE_DUR;
        }
    }

    void finish_dram_fill(DirMissRec& r) {
        auto& way = sets[r.set][r.way];
        way.valid = true;
        way.dirty = false;
        way.ref = true;
        way.tag = (r.line >> 6) & 0x3Fu;
        way.rrpv = insertion_rrpv(r.set);
        way.data = r.data;
        way.pinned = false;
        if (r.req.kind == MSG_PREFETCH) {
            way.dstate = DIR_S;
            way.sharers = static_cast<u8>(1u << r.req.src);
            r.resp_kind = MSG_DATA_S;
        } else if (r.req.kind == MSG_GETS) {
            way.dstate = DIR_E;
            way.owner = r.req.src;
            way.sharers = static_cast<u8>(1u << r.req.src);
            r.resp_kind = MSG_DATA_E;
            if (r.req.is_lrw) register_lrw(r.req.src, r.line);
        } else { // MSG_GETM
            way.dstate = DIR_E;
            way.owner = r.req.src;
            way.sharers = static_cast<u8>(1u << r.req.src);
            r.resp_kind = MSG_DATA_M;
        }
        r.l2_delay = r.from_wbb ? 2 : 0;
        r.phase = REC_WAIT_RESP_TX;
    }

    void step(Fabric& fab, MemCtrl& mc) {
        // 1. Tick down progress leases, L2 busy, and pending ages
        for (int c = 0; c < 3; ++c) {
            if (resv[c].lease > 0) --resv[c].lease;
        }
        if (l2_busy > 0) --l2_busy;

        for (int i = 0; i < 8; ++i) {
            if (pending[i].valid && pending[i].age < 31) ++pending[i].age;
        }

        // Track start-of-tick free miss record count & whether a DRAM fill occupies L2 this tick
        int free_recs_at_start = free_rec_count();
        bool dir_recs_idle_at_start = (free_recs_at_start == 4);
        bool dram_fill_this_tick = (!mc.resp_skid.empty() && !mc.resp_skid.front().is_write_ack);
        u16 released_lines[8]{};
        int released_cnt = 0;
        auto line_blocked = [&](u16 line) -> bool {
            if (line_in_active_rec(line)) return true;
            for (int k = 0; k < released_cnt; ++k)
                if (released_lines[k] == line) return true;
            return false;
        };

        // Strict reverse internal dataflow order (no same-tick fall-through!):
        // A0. Send ready WB_ACKs on VC2 (without occupying a miss record!)
        for (auto& wa : wb_acks) if (wa.delay > 0) --wa.delay;
        if (!wb_acks.empty() && wb_acks.front().delay == 0) {
            if (fab.can_offer(3, wb_acks.front().dst, 2)) {
                NetMsg resp{};
                resp.kind = MSG_WB_ACK;
                resp.src = 3;
                resp.dst = wb_acks.front().dst;
                resp.vc = 2;
                resp.line = wb_acks.front().line;
                fab.offer(resp);
                wb_acks.pop_front();
            }
        }

        // A. Advance EXISTING active miss records (VC1 sends, retry DRAM sends, VC2 resp sends)
        for (int i = 0; i < 4; ++i) {
            auto& r = recs[i];
            if (r.phase == REC_IDLE) continue;
            if (r.l2_delay > 0) { --r.l2_delay; continue; }

            // Send queued peer messages (1 msg/tick from Dir port!)
            if ((r.phase == REC_WAIT_VIC_INV || r.phase == REC_WAIT_PEERS) && r.peers_to_send != 0) {
                for (int c = 0; c < 3; ++c) {
                    if (r.peers_to_send & (1u << c)) {
                        if (fab.can_offer(3, static_cast<u8>(c), 1)) {
                            NetMsg m{};
                            m.kind = r.peer_msg_kind;
                            m.src = 3;
                            m.dst = static_cast<u8>(c);
                            m.vc = 1;
                            m.line = (r.phase == REC_WAIT_VIC_INV) ? r.vic_line : r.line;
                            m.dir_rec = static_cast<u8>(i);
                            fab.offer(m);
                            r.peers_to_send &= static_cast<u8>(~(1u << c));
                        }
                        break;
                    }
                }
            }

            // Retry DRAM read if it could not be pushed at record allocation
            if (r.need_dram && !r.dram_sent) {
                int wi = find_wbb(r.line);
                if (wi >= 0 && wbb[wi].ready) {
                    r.dram_sent = true;
                    r.dram_done = true;
                    r.from_wbb = true;
                    r.data = wbb[wi].data;
                } else if (wi < 0 && mc.can_accept_req()) {
                    McReq rd{};
                    rd.is_write = false;
                    rd.core = r.req.src;
                    rd.dir_rec = static_cast<u8>(i);
                    rd.line = r.line;
                    mc.push_req(rd);
                    r.dram_sent = true;
                }
            }

            // Complete DRAM wait if already ready (e.g., WBB snoop or victim finished after DRAM)
            if (r.phase == REC_WAIT_DRAM && r.dram_done) {
                finish_dram_fill(r);
                continue; // offer VC2 on next tick
            }

            // Send response on VC2
            if (r.phase == REC_WAIT_RESP_TX) {
                if (fab.can_offer(3, r.req.src, 2)) {
                    NetMsg resp{};
                    resp.kind = r.resp_kind;
                    resp.src = 3;
                    resp.dst = r.req.src;
                    resp.vc = 2;
                    resp.line = r.line;
                    resp.is_pf = (r.req.kind == MSG_PREFETCH);
                    resp.data = r.data;
                    fab.offer(resp);
                    released_lines[released_cnt++] = r.line;
                    if (r.has_victim) released_lines[released_cnt++] = r.vic_line;
                    r.phase = REC_IDLE;
                }
            }
        }

        // B. WBB drain hysteresis & issue ready WBB writes to MC
        int wu = wbb_used_count();
        if (wu >= 4) wbb_draining = true;
        else if (wu <= 1) wbb_draining = false;

        for (int i = 0; i < 4; ++i) {
            if (wbb[i].valid && wbb[i].ready && !wbb[i].sent) {
                bool allow = wbb_draining || (mc.req_skid.empty() && mc.next_req_skid.empty() && mc.queue.empty());
                if (allow && mc.can_accept_req()) {
                    McReq wr{};
                    wr.is_write = true;
                    wr.core = 3;
                    wr.dir_rec = static_cast<u8>(i);
                    wr.line = wbb[i].line;
                    wr.data = wbb[i].data;
                    mc.push_req(wr);
                    wbb[i].sent = true;
                    break;
                }
            }
        }

        // C. ECC Scrub OR Four-tier arbitration over EXISTING pending[8] (when l2_busy == 0)
        bool has_pending_req = false;
        for (int i = 0; i < 8; ++i) if (pending[i].valid) has_pending_req = true;

        bool do_scrub = false;
        if (l2_busy == 0 && scrub_pending > 0) {
            if (scrub_pending >= 2 || (!has_pending_req && dir_recs_idle_at_start)) {
                do_scrub = true;
            }
        }
        if (do_scrub) {
            auto& way = sets[scrub_set][scrub_way];
            if (way.valid && !way.pinned) {
                if (way.ref) {
                    way.ref = false;
                } else if (way.rrpv < 3) {
                    ++way.rrpv;
                }
                if (way.dirty && way.dstate == DIR_U && wbb_used_count() < 3) {
                    u16 sline = static_cast<u16>((static_cast<u16>(way.tag) << 6) | scrub_set);
                    if (!line_in_active_rec(sline) && find_wbb(sline) < 0) {
                        alloc_wbb(sline, true, way.data);
                        way.dirty = false;
                    }
                }
            }
            ++scrub_way;
            if (scrub_way == 4) {
                scrub_way = 0;
                scrub_set = static_cast<u8>((scrub_set + 1) & 63u);
            }
            --scrub_pending;
            l2_busy = 3;
        } else if (l2_busy == 0 && !dram_fill_this_tick) {
            bool core_waiting[3] = {false, false, false};
            for (int i = 0; i < 8; ++i) {
                if (pending[i].valid && pending[i].msg.src < 3) core_waiting[pending[i].msg.src] = true;
            }
            int best_idx = -1;
            int best_tier = -1;
            int best_def = -1;
            int best_ord = 99;

            for (int i = 0; i < 8; ++i) {
                if (!pending[i].valid) continue;
                const auto& m = pending[i].msg;
                if (line_blocked(m.line)) continue;
                if ((m.kind == MSG_GETM || m.kind == MSG_UPGRADE) && lease_blocks(m.src, m.line))
                    continue;

                int tier = 1;
                if (m.kind == MSG_WB) tier = 3;
                else if (m.kind == MSG_PREFETCH) {
                    if (free_recs_at_start < 2 || wbb_used_count() >= 3) continue;
                    tier = 0;
                } else if (pending[i].age >= 16) {
                    tier = 2;
                }

                if (m.kind != MSG_WB && free_recs_at_start == 0) continue;

                if (m.kind != MSG_WB && !(m.kind == MSG_UPGRADE && m.is_scw) && find_way(m.line) < 0) {
                    u8 s = m.line & 63u;
                    bool all_pinned = true;
                    for (int w = 0; w < 4; ++w) if (!sets[s][w].pinned) all_pinned = false;
                    if (all_pinned) continue;
                    if (wbb_used_count() >= 4) continue;
                }

                int ord = (static_cast<int>(m.src) - static_cast<int>(arb_cursor) + 3) % 3;
                int def = (m.src < 3) ? deficit[m.src] : 0;
                bool better = false;
                if (best_idx < 0) better = true;
                else if (tier != best_tier) better = (tier > best_tier);
                else if (def != best_def) better = (def > best_def);
                else if (ord != best_ord) better = (ord < best_ord);
                else if (pending[i].age > pending[best_idx].age) better = true;

                if (better) {
                    best_idx = i;
                    best_tier = tier;
                    best_def = def;
                    best_ord = ord;
                }
            }

            if (best_idx >= 0) {
                NetMsg m = pending[best_idx].msg;
                pending[best_idx].valid = false;
                u8 winner = m.src;
                if (winner < 3) {
                    arb_cursor = static_cast<u8>((winner + 1) % 3);
                    for (int c = 0; c < 3; ++c) {
                        if (c != winner && core_waiting[c] && deficit[c] < 63) ++deficit[c];
                    }
                    if (deficit[winner] > 0) --deficit[winner];
                }

                if (m.kind == MSG_WB) {
                    int w = find_way(m.line);
                    if (w >= 0) {
                        auto& way = sets[m.line & 63u][w];
                        if (way.dstate == DIR_E && way.owner == m.src) {
                            way.data = m.data;
                            way.dirty = true;
                            way.dstate = DIR_U;
                            way.sharers = 0;
                        }
                    }
                    wb_acks.push_back({m.src, m.line, 1});
                    l2_busy = 1;
                } else {
                    int ri = -1;
                    for (int k = 0; k < 4; ++k) if (recs[k].phase == REC_IDLE) { ri = k; break; }
                    auto& r = recs[ri];
                    r = DirMissRec{};
                    r.req = m;
                    r.line = m.line;
                    r.set = m.line & 63u;
                    int w = find_way(m.line);

                    if (m.kind == MSG_UPGRADE && m.is_scw && (!resv[m.src].valid || resv[m.src].line != m.line)) {
                        r.l2_delay = 0;
                        r.resp_kind = MSG_SCW_FAIL;
                        r.phase = REC_WAIT_RESP_TX;
                        l2_busy = 2;
                    } else {
                        // Promote stale non-SCW UPGRADE (core was invalidated while in flight) -> GETM!
                        if (m.kind == MSG_UPGRADE && !m.is_scw) {
                            if (w < 0 || !(sets[r.set][w].sharers & (1u << m.src))) {
                                m.kind = MSG_GETM;
                                r.req.kind = MSG_GETM;
                            }
                        }
                        if (m.kind == MSG_GETM || m.kind == MSG_UPGRADE) {
                            break_resv(m.line, m.src);
                        }

                        if (w >= 0) {
                            // L2 HIT!
                            auto& way = sets[r.set][w];
                            way.ref = true;
                            way.rrpv = 0;
                            r.way = static_cast<u8>(w);
                            r.data = way.data;

                            if (m.kind == MSG_GETS || m.kind == MSG_PREFETCH) {
                                if (way.dstate == DIR_U || (way.dstate == DIR_E && way.owner == m.src)) {
                                    if (m.kind == MSG_PREFETCH) {
                                        way.dstate = DIR_S;
                                        way.sharers = static_cast<u8>(1u << m.src);
                                        r.resp_kind = MSG_DATA_S;
                                    } else {
                                        way.dstate = DIR_E;
                                        way.owner = m.src;
                                        way.sharers = static_cast<u8>(1u << m.src);
                                        r.resp_kind = MSG_DATA_E;
                                        if (m.is_lrw) register_lrw(m.src, m.line);
                                    }
                                    r.l2_delay = 2;
                                    l2_busy = 3;
                                    r.phase = REC_WAIT_RESP_TX;
                                } else if (way.dstate == DIR_S) {
                                    way.sharers |= static_cast<u8>(1u << m.src);
                                    if (m.is_lrw) register_lrw(m.src, m.line);
                                    r.resp_kind = MSG_DATA_S;
                                    r.l2_delay = 2;
                                    l2_busy = 3;
                                    r.phase = REC_WAIT_RESP_TX;
                                } else { // DIR_E owned by peer
                                    way.pinned = true;
                                    r.peers_to_send = static_cast<u8>(1u << way.owner);
                                    r.peer_msg_kind = MSG_FWD_GETS;
                                    r.pending_acks = 1;
                                    r.l2_delay = 1;
                                    l2_busy = 2;
                                    r.phase = REC_WAIT_PEERS;
                                }
                            } else { // MSG_GETM or MSG_UPGRADE
                                u8 peers = static_cast<u8>(way.sharers & ~(1u << m.src));
                                if (way.dstate == DIR_E && way.owner != m.src) {
                                    way.pinned = true;
                                    r.peers_to_send = static_cast<u8>(1u << way.owner);
                                    r.peer_msg_kind = MSG_FWD_GETM;
                                    r.pending_acks = 1;
                                    r.l2_delay = 1;
                                    l2_busy = 2;
                                    r.phase = REC_WAIT_PEERS;
                                } else if (peers != 0) {
                                    way.pinned = true;
                                    r.peers_to_send = peers;
                                    r.peer_msg_kind = MSG_INV;
                                    u8 cnt = 0;
                                    for (int c = 0; c < 3; ++c) if (peers & (1u << c)) ++cnt;
                                    r.pending_acks = cnt;
                                    r.l2_delay = 1;
                                    l2_busy = 2;
                                    r.phase = REC_WAIT_PEERS;
                                } else {
                                    way.dstate = DIR_E;
                                    way.owner = m.src;
                                    way.sharers = static_cast<u8>(1u << m.src);
                                    if (m.kind == MSG_UPGRADE) {
                                        if (m.is_scw) {
                                            resv[m.src].valid = false;
                                            resv[m.src].lease = 0;
                                            resv[m.src].starv = 0;
                                            r.resp_kind = MSG_SCW_OK;
                                        } else {
                                            r.resp_kind = MSG_UPG_OK;
                                        }
                                    } else {
                                        r.resp_kind = MSG_DATA_M;
                                    }
                                    r.l2_delay = 2;
                                    l2_busy = 3;
                                    r.phase = REC_WAIT_RESP_TX;
                                }
                            }
                        } else {
                            // L2 MISS!
                            update_psel_on_miss(r.set);
                            int vw = pick_victim(r.set);
                            auto& vway = sets[r.set][vw];
                            vway.pinned = true;
                            r.way = static_cast<u8>(vw);
                            r.is_l2_miss = true;
                            r.need_dram = true;
                            r.l2_delay = 0;
                            l2_busy = 1;

                            if (vway.valid) {
                                u16 vline = static_cast<u16>((static_cast<u16>(vway.tag) << 6) | r.set);
                                r.has_victim = true;
                                r.vic_line = vline;
                                r.vic_dirty = vway.dirty;
                                if (vway.dstate == DIR_E || vway.sharers != 0) {
                                    if (vway.dirty || vway.dstate == DIR_E) {
                                        r.wbb_idx = alloc_wbb(vline, vway.dirty && vway.dstate != DIR_E, vway.data);
                                    }
                                    r.peers_to_send = vway.sharers;
                                    r.peer_msg_kind = MSG_INCL_INV;
                                    u8 cnt = 0;
                                    for (int c = 0; c < 3; ++c) if (vway.sharers & (1u << c)) ++cnt;
                                    r.pending_acks = cnt;
                                    r.l2_delay = 1;
                                    r.phase = REC_WAIT_VIC_INV;
                                } else {
                                    if (vway.dirty) {
                                        alloc_wbb(vline, true, vway.data);
                                    }
                                    vway.valid = false;
                                    vway.dirty = false;
                                    vway.dstate = DIR_I;
                                    vway.sharers = 0;
                                    break_resv(vline, -1);
                                    r.has_victim = false;
                                    r.phase = REC_WAIT_DRAM;
                                }
                            } else {
                                r.phase = REC_WAIT_DRAM;
                            }

                            // Push DRAM read right away into MC next_req_skid (arrives at MC queue on t_M+7!)
                            int wi = find_wbb(r.line);
                            if (wi >= 0 && wbb[wi].ready) {
                                r.dram_sent = true;
                                r.dram_done = true;
                                r.from_wbb = true;
                                r.data = wbb[wi].data;
                            } else if (wi < 0 && mc.can_accept_req()) {
                                McReq rd{};
                                rd.is_write = false;
                                rd.core = r.req.src;
                                rd.dir_rec = static_cast<u8>(ri);
                                rd.line = r.line;
                                mc.push_req(rd);
                                r.dram_sent = true;
                            }
                        }
                    }
                }
            }
        }

        // D. Handle incoming peer responses on Fabric VC2 (FWD_DATA, FWD_ACK, INV_ACK)
        if (fab.rx_has(3, 2)) {
            NetMsg m = fab.rx_pop(3, 2);
            auto& r = recs[m.dir_rec];
            if (r.phase == REC_WAIT_VIC_INV) {
                if (m.dirty) {
                    r.vic_dirty = true;
                    if (r.wbb_idx >= 0) {
                        wbb[r.wbb_idx].data = m.data;
                        wbb[r.wbb_idx].ready = true;
                    }
                }
                if (r.pending_acks > 0) --r.pending_acks;
                if (r.pending_acks == 0) {
                    if (r.wbb_idx >= 0 && !r.vic_dirty) {
                        wbb[r.wbb_idx].valid = false;
                        r.wbb_idx = -1;
                    }
                    sets[r.set][r.way].valid = false;
                    sets[r.set][r.way].dirty = false;
                    sets[r.set][r.way].dstate = DIR_I;
                    sets[r.set][r.way].sharers = 0;
                    break_resv(r.vic_line, -1);
                    if (r.dram_done) {
                        finish_dram_fill(r);
                    } else {
                        r.phase = REC_WAIT_DRAM;
                    }
                }
            } else if (r.phase == REC_WAIT_PEERS) {
                if (m.kind == MSG_FWD_DATA || m.dirty) {
                    r.got_dirty_fwd = true;
                    r.data = m.data;
                }
                if (m.silent_evict) r.peer_silent_evict = true;
                if (r.pending_acks > 0) --r.pending_acks;
                if (r.pending_acks == 0) {
                    auto& way = sets[r.set][r.way];
                    if (r.got_dirty_fwd) {
                        way.data = r.data;
                        way.dirty = true;
                        if (l2_busy < 3) l2_busy = 3;
                    } else {
                        r.data = way.data;
                    }
                    if (r.req.kind == MSG_GETS) {
                        if (r.peer_silent_evict) {
                            way.dstate = DIR_E;
                            way.owner = r.req.src;
                            way.sharers = static_cast<u8>(1u << r.req.src);
                            r.resp_kind = MSG_DATA_E;
                        } else {
                            way.dstate = DIR_S;
                            way.sharers = static_cast<u8>(way.sharers | (1u << r.req.src));
                            r.resp_kind = MSG_DATA_S;
                        }
                        if (r.req.is_lrw) register_lrw(r.req.src, r.line);
                    } else if (r.req.kind == MSG_PREFETCH) {
                        way.dstate = DIR_S;
                        if (r.peer_silent_evict) way.sharers = static_cast<u8>(1u << r.req.src);
                        else way.sharers = static_cast<u8>(way.sharers | (1u << r.req.src));
                        r.resp_kind = MSG_DATA_S;
                    } else if (r.req.kind == MSG_GETM) {
                        way.dstate = DIR_E;
                        way.owner = r.req.src;
                        way.sharers = static_cast<u8>(1u << r.req.src);
                        r.resp_kind = MSG_DATA_M;
                    } else if (r.req.kind == MSG_UPGRADE) {
                        way.dstate = DIR_E;
                        way.owner = r.req.src;
                        way.sharers = static_cast<u8>(1u << r.req.src);
                        if (r.req.is_scw) {
                            resv[r.req.src].valid = false;
                            resv[r.req.src].lease = 0;
                            resv[r.req.src].starv = 0;
                            r.resp_kind = MSG_SCW_OK;
                        } else {
                            r.resp_kind = MSG_UPG_OK;
                        }
                    }
                    way.pinned = false;
                    r.l2_delay = 0;
                    r.phase = REC_WAIT_RESP_TX;
                }
            }
        }

        // E. Consume DRAM responses from MC resp_skid
        if (!mc.resp_skid.empty()) {
            McResp mr = mc.resp_skid.front();
            mc.resp_skid.pop_front();
            if (mr.is_write_ack) {
                if (mr.dir_rec < 4 && wbb[mr.dir_rec].valid) {
                    wbb[mr.dir_rec].valid = false;
                    wbb[mr.dir_rec].sent = false;
                }
            } else {
                auto& r = recs[mr.dir_rec];
                if (r.phase == REC_WAIT_DRAM) {
                    r.dram_done = true;
                    r.data = mr.data;
                    finish_dram_fill(r);
                } else if (r.phase == REC_WAIT_VIC_INV) {
                    r.dram_done = true;
                    r.data = mr.data;
                }
            }
        }

        // F. Intake from Fabric VC0 (Requests) into 8 pending entries (for arbitration NEXT tick)
        if (fab.rx_has(3, 0)) {
            if (fab.rx_front(3, 0).kind == MSG_LRW_REG) {
                NetMsg m = fab.rx_pop(3, 0);
                register_lrw(m.src, m.line);
            } else {
                for (int i = 0; i < 8; ++i) {
                    if (!pending[i].valid) {
                        pending[i].valid = true;
                        pending[i].msg = fab.rx_pop(3, 0);
                        pending[i].age = 0;
                        break;
                    }
                }
            }
        }

        // G. Free-running 7-bit ECC scrub timer (fires at end of T64, T128, ... -> available T65, T129, ...)
        ++scrub_timer;
        if (scrub_timer == SCRUB_PERIOD) {
            scrub_timer = 0;
            if (scrub_pending < 7) ++scrub_pending;
        }
    }
};

// ---------------- Checkpoint Record ----------------
struct CkptRecord {
    u32 core = 0;
    u32 idx = 0;
    u32 dt = 0;
    u32 digest = 0;
};

} // anonymous namespace

// ---------------- DeviceVp::Impl ----------------
struct DeviceVp::Impl {
    // Preloaded images (preserved across runs)
    std::array<std::array<u32, 1024>, 3> imem{};
    std::array<std::array<bool, 1024>, 3> imem_loaded{};
    std::array<u8, 65536> init_mem{};
    u32 target_ops = 128;
    u32 run_cap = 300000;

    // Results exposed via TLM registers
    u32 status_reg = 0;
    std::array<u32, 3> totals{};
    u32 mem_crc = 0;
    std::vector<CkptRecord> records;

    // Live simulation state
    std::array<u8, 65536> dram{};
    std::array<Core, 3> cores{};
    SharedDivider divider{};
    Fabric fabric{};
    Directory dir{};
    MemCtrl mc{};
    bool exec_error = false;

    Impl() {
        for (int c = 0; c < 3; ++c) {
            imem[c].fill(0);
            imem_loaded[c].fill(false);
        }
        init_mem.fill(0);
    }

    PipeInsn fetch_insn(Core& core) {
        PipeInsn ins{};
        ins.valid = true;
        ins.pc = core.fetch_pc;
        ins.loaded = imem_loaded[core.id][ins.pc];
        ins.word = imem[core.id][ins.pc];
        ins.op = static_cast<u8>((ins.word >> 26) & 0x3Fu);
        u8 f22 = static_cast<u8>((ins.word >> 22) & 0xFu);
        u8 f18 = static_cast<u8>((ins.word >> 18) & 0xFu);
        u8 f14 = static_cast<u8>((ins.word >> 14) & 0xFu);

        if (ins.op <= OP_REMU) {
            ins.rd = (f22 == 0 || f22 == 15) ? 0 : f22;
            ins.ra = f18; ins.rb = f14;
            ins.uses_a = true; ins.uses_b = true;
        } else if (ins.op >= OP_ADDI && ins.op <= OP_LRW) {
            ins.rd = (f22 == 0 || f22 == 15) ? 0 : f22;
            ins.ra = f18;
            ins.imm = sext12(ins.word);
            ins.uses_a = true;
        } else if (ins.op == OP_LUI) {
            ins.rd = (f22 == 0 || f22 == 15) ? 0 : f22;
            ins.imm = static_cast<i32>(ins.word & 0xFFFFu);
        } else if (ins.op == OP_STW || ins.op == OP_STH) {
            ins.rb = f22; ins.ra = f18;
            ins.imm = sext12(ins.word);
            ins.uses_a = true; ins.uses_b = true;
        } else if (ins.op == OP_FENCE) {
            // none
        } else if (ins.op == OP_SCW) {
            ins.rd = (f22 == 0 || f22 == 15) ? 0 : f22;
            ins.ra = f18; ins.rb = f14;
            ins.imm = sext12(ins.word);
            ins.uses_a = true; ins.uses_b = true;
        } else if (is_cond_br(ins.op)) {
            ins.ra = f22; ins.rb = f18;
            ins.target = static_cast<u16>(ins.word & 0x3FFu);
            ins.uses_a = true; ins.uses_b = true;
        } else if (ins.op == OP_JMP) {
            ins.target = static_cast<u16>(ins.word & 0x3FFu);
        } else if (ins.op == OP_CALL) {
            ins.rd = 14;
            ins.target = static_cast<u16>(ins.word & 0x3FFu);
        } else if (ins.op == OP_RET) {
            ins.ra = 14;
            ins.uses_a = true;
        }

        // Snapshot speculative BP state before modifying it
        ins.snap_gh = core.bp.gh;
        ins.snap_ras = core.bp.ras;

        u16 fallthrough = static_cast<u16>((ins.pc + 1u) & 0x3FFu);
        ins.pred_taken = false;
        ins.pred_target = fallthrough;

        const auto& be = core.bp.btb[ins.pc & 15u];
        bool btb_hit = be.valid && be.tag == ((ins.pc >> 4) & 0x3Fu);

        if (btb_hit) {
            if (be.type == BTB_JMP) {
                ins.pred_taken = true;
                ins.pred_target = be.target;
            } else if (be.type == BTB_CALL) {
                ins.pred_taken = true;
                ins.pred_target = be.target;
            } else if (be.type == BTB_RET) {
                if (core.bp.ras.depth > 0) {
                    core.bp.ras.top = static_cast<u8>((core.bp.ras.top + 3u) & 3u);
                    --core.bp.ras.depth;
                    ins.pred_taken = true;
                    ins.pred_target = core.bp.ras.stack[core.bp.ras.top];
                }
            } else if (be.type == BTB_BR) {
                bool bp_unused, gp_unused;
                if (core.bp.predict_dir(ins.pc, core.bp.gh, bp_unused, gp_unused)) {
                    ins.pred_taken = true;
                    ins.pred_target = be.target;
                }
            }
        }

        // Speculative GH & RAS updates on fetch (verified by P12 C2, P13 C1, P14 C1, P15 C0!)
        if (is_cond_br(ins.op)) {
            core.bp.gh = static_cast<u8>(((core.bp.gh << 1) | (ins.pred_taken ? 1u : 0u)) & 0xFFu);
        } else if (ins.op == OP_CALL) {
            core.bp.ras.stack[core.bp.ras.top] = fallthrough;
            core.bp.ras.top = static_cast<u8>((core.bp.ras.top + 1u) & 3u);
            if (core.bp.ras.depth < 4) ++core.bp.ras.depth;
        }

        core.fetch_pc = ins.pred_taken ? ins.pred_target : fallthrough;
        return ins;
    }

    // Core L1 + LSU + Prefetcher + Snoop tick
    void step_core_l1(Core& core) {
        u8 cid = core.id;
        bool backoff_set_this_tick = false;
        if (core.pf.cooldown > 0) --core.pf.cooldown;

        // 0. Try to send pending snoop response on VC2 (dirty L1 SRAM snoop occupies L1 port on readback)
        bool snoop_busy_port = false;
        if (core.pend_snoop_resp) {
            if (core.snoop_resp_msg.dirty) snoop_busy_port = true;
            if (fabric.can_offer(cid, 3, 2)) {
                fabric.offer(core.snoop_resp_msg);
                core.pend_snoop_resp = false;
            }
        }

        // 1. Try to send queued demand MSHR request on VC0 (higher priority than dirty WB!)
        if (core.mshr.active && !core.mshr.req_sent) {
            if (fabric.can_offer(cid, 3, 0)) {
                NetMsg m{};
                m.src = cid; m.dst = 3; m.vc = 0;
                m.line = core.mshr.line;
                m.is_lrw = core.mshr.is_lrw;
                m.is_scw = core.mshr.is_scw;
                if (core.mshr.is_upgrade) m.kind = MSG_UPGRADE;
                else if (core.mshr.is_store_drain || core.mshr.is_scw) m.kind = MSG_GETM;
                else m.kind = MSG_GETS;
                fabric.offer(m);
                core.mshr.req_sent = true;
            }
        }

        // 2. Try to send pending dirty victim WB on VC0
        if (core.vlat.valid && !core.vlat.wb_sent) {
            if (fabric.can_offer(cid, 3, 0)) {
                NetMsg m{};
                m.kind = MSG_WB;
                m.src = cid;
                m.dst = 3;
                m.vc = 0;
                m.line = core.vlat.line;
                m.dirty = true;
                m.data = core.vlat.data;
                fabric.offer(m);
                core.vlat.wb_sent = true;
            }
        }

        // 3. Try to send pending async LRW_REG on VC0
        if (core.pend_lrw_reg) {
            if (fabric.can_offer(cid, 3, 0)) {
                NetMsg m{};
                m.kind = MSG_LRW_REG;
                m.src = cid;
                m.dst = 3;
                m.vc = 0;
                m.line = core.pend_lrw_reg_line;
                fabric.offer(m);
                core.pend_lrw_reg = false;
            }
        }

        // 4. Try to send queued prefetch request on VC0 (or launch pending 2nd-line latch!)
        if (!core.pf.pf_active && core.pf.pend2_valid) {
            u16 l2 = core.pf.pend2_line;
            core.pf.pend2_valid = false;
            if (core.find_way(l2) < 0 && (!core.mshr.active || core.mshr.line != l2)
                && (!core.vlat.valid || core.vlat.line != l2)) {
                core.pf.pf_active = true;
                core.pf.pf_line = l2;
                core.pf.pf_merged = false;
                core.pf_req_queued = true;
                core.pf.record_issue();
            }
        }
        if (core.pf.pf_active && core.pf_req_queued) {
            if (fabric.can_offer(cid, 3, 0)) {
                NetMsg m{};
                m.kind = MSG_PREFETCH;
                m.src = cid; m.dst = 3; m.vc = 0;
                m.line = core.pf.pf_line;
                m.is_pf = true;
                fabric.offer(m);
                core.pf_req_queued = false;
            }
        }

        // Helper to apply SB entry into L1 way
        auto apply_sb = [&](L1Way& way, const SbEntry& e) {
            u8 off = e.addr & 12u;
            for (int b = 0; b < 4; ++b) {
                if (e.mask & (1u << b))
                    way.data[off + b] = static_cast<u8>((e.data >> (8 * b)) & 0xFFu);
            }
            way.state = L1_M;
            way.rrpv = 0;
            if (way.pf_untested) {
                way.pf_untested = false;
                core.pf.record_use();
            }
        };

        auto read_from_line = [&](const LineData& ld, u16 addr, u8 op) -> u32 {
            if (op == OP_LDH) {
                u8 off = addr & 14u;
                return static_cast<u32>(ld[off]) | (static_cast<u32>(ld[off + 1]) << 8);
            } else {
                u8 off = addr & 12u;
                return static_cast<u32>(ld[off])
                     | (static_cast<u32>(ld[off + 1]) << 8)
                     | (static_cast<u32>(ld[off + 2]) << 16)
                     | (static_cast<u32>(ld[off + 3]) << 24);
            }
        };

        auto peek_victim_dirty = [&](u8 s_idx) -> bool {
            for (int w = 0; w < 4; ++w)
                if (core.sets[s_idx][w].state == L1_I) return false;
            int best_w = 0;
            int min_inc = 99;
            for (int w = 0; w < 4; ++w) {
                int inc = 3 - static_cast<int>(core.sets[s_idx][w].rrpv);
                if (inc < min_inc) { min_inc = inc; best_w = w; }
            }
            return core.sets[s_idx][best_w].state == L1_M;
        };

        auto prepare_miss_way = [&](u16 line) -> bool {
            u8 s_idx = line & 15u;
            for (int w = 0; w < 4; ++w)
                if (core.sets[s_idx][w].state == L1_I) return true;
            if (core.vlat.valid && peek_victim_dirty(s_idx)) return false;
            int w = core.pick_victim(s_idx);
            auto& vw = core.sets[s_idx][w];
            if (vw.state != L1_I) {
                u16 vline = static_cast<u16>((static_cast<u16>(vw.tag) << 4) | s_idx);
                if (core.resv_valid && core.resv_line == vline) core.resv_valid = false;
                if (vw.state == L1_M) {
                    core.vlat.valid = true;
                    core.vlat.wb_sent = false;
                    core.vlat.line = vline;
                    core.vlat.data = vw.data;
                }
                vw.state = L1_I;
            }
            return true;
        };

        auto install_l1_line = [&](u16 line, L1State st, const LineData& data, bool is_pf) -> int {
            int w = core.find_way(line);
            u8 s = line & 15u;
            if (w < 0) {
                w = core.pick_victim(s);
                auto& vw = core.sets[s][w];
                if (vw.state != L1_I) {
                    u16 vline = static_cast<u16>((static_cast<u16>(vw.tag) << 4) | s);
                    if (core.resv_valid && core.resv_line == vline) core.resv_valid = false;
                    if (vw.state == L1_M) {
                        // Move dirty victim into dirty victim latch
                        core.vlat.valid = true;
                        core.vlat.wb_sent = false;
                        core.vlat.line = vline;
                        core.vlat.data = vw.data;
                    }
                }
                vw.tag = (line >> 4) & 0xFFu;
                vw.rrpv = is_pf ? 3 : 2;
                vw.pf_untested = is_pf;
            } else {
                if (!is_pf) {
                    core.sets[s][w].rrpv = 0;
                    if (core.sets[s][w].pf_untested) {
                        core.sets[s][w].pf_untested = false;
                        core.pf.record_use();
                    }
                }
            }
            core.sets[s][w].state = st;
            core.sets[s][w].data = data;
            return w;
        };

        // Shared single-port L1 cache arbitration per tick:
        // Priority: 1. Snoop (VC1), 2. Fill/Response (VC2), 3. Urgent SB Drain, 4. Demand (skid), 5. Background SB Drain
        bool port_used = snoop_busy_port;

        // Priority 1: Snoop from VC1
        if (!port_used && fabric.rx_has(cid, 1) && !core.pend_snoop_resp) {
            NetMsg m = fabric.rx_pop(cid, 1);
            port_used = true;
            NetMsg rsp{};
            rsp.src = cid; rsp.dst = 3; rsp.vc = 2;
            rsp.line = m.line; rsp.dir_rec = m.dir_rec;

            int w = core.find_way(m.line);
            bool in_vlat = core.vlat.valid && core.vlat.line == m.line;

            if (m.kind == MSG_FWD_GETS) {
                if (w >= 0 && core.sets[m.line & 15u][w].state == L1_M) {
                    auto& way = core.sets[m.line & 15u][w];
                    rsp.kind = MSG_FWD_DATA;
                    rsp.dirty = true;
                    rsp.data = way.data;
                    way.state = L1_S;
                } else if (in_vlat) {
                    rsp.kind = MSG_FWD_DATA;
                    rsp.dirty = true;
                    rsp.data = core.vlat.data;
                } else if (w >= 0 && core.sets[m.line & 15u][w].state == L1_E) {
                    core.sets[m.line & 15u][w].state = L1_S;
                    rsp.kind = MSG_FWD_ACK;
                } else {
                    rsp.kind = MSG_FWD_ACK;
                    rsp.silent_evict = (w < 0);
                }
            } else { // MSG_FWD_GETM, MSG_INV, MSG_INCL_INV
                if (core.resv_valid && core.resv_line == m.line) core.resv_valid = false;
                if (w >= 0) {
                    auto& way = core.sets[m.line & 15u][w];
                    if (way.state == L1_M) {
                        rsp.kind = (m.kind == MSG_FWD_GETM) ? MSG_FWD_DATA : MSG_INV_ACK;
                        rsp.dirty = true;
                        rsp.data = way.data;
                    } else {
                        rsp.kind = (m.kind == MSG_FWD_GETM) ? MSG_FWD_ACK : MSG_INV_ACK;
                    }
                    way.state = L1_I;
                } else if (in_vlat) {
                    rsp.kind = (m.kind == MSG_FWD_GETM) ? MSG_FWD_DATA : MSG_INV_ACK;
                    rsp.dirty = true;
                    rsp.data = core.vlat.data;
                } else {
                    rsp.kind = (m.kind == MSG_FWD_GETM) ? MSG_FWD_ACK : MSG_INV_ACK;
                }
            }
            if (in_vlat && w < 0 && fabric.can_offer(cid, 3, 2)) {
                fabric.offer(rsp);
            } else {
                core.pend_snoop_resp = true;
                core.snoop_resp_msg = rsp;
            }
        }

        // Priority 2: Demand Fill / Response from VC2 (Prefetch fills run at lower priority than Demand!)
        auto try_vc2_fill = [&](bool allow_pf) -> bool {
            if (!fabric.rx_has(cid, 2)) return false;
            const NetMsg& peek = fabric.rx_front(cid, 2);
            bool is_unmerged_pf = (peek.is_pf && core.pf.pf_active && core.pf.pf_line == peek.line && !core.pf.pf_merged);
            if (is_unmerged_pf && !allow_pf) return false;
            if (peek.kind == MSG_WB_ACK) {
                fabric.rx_pop(cid, 2);
                if (core.vlat.valid && core.vlat.line == peek.line) {
                    core.vlat.valid = false;
                    core.vlat.wb_sent = false;
                }
                return true;
            }
            bool need_alloc = (peek.kind == MSG_DATA_E || peek.kind == MSG_DATA_S || peek.kind == MSG_DATA_M)
                              && core.find_way(peek.line) < 0;
            bool blocked_vlat = false;
            if (need_alloc && core.vlat.valid) {
                if (peek_victim_dirty(peek.line & 15u)) blocked_vlat = true;
            }
            if (blocked_vlat) return false;
            NetMsg m = fabric.rx_pop(cid, 2);
            if (m.is_pf && core.pf.pf_active && core.pf.pf_line == m.line) {
                int w = install_l1_line(m.line, L1_S, m.data, !core.pf.pf_merged);
                bool merged = core.pf.pf_merged;
                core.pf.pf_active = false;
                core.pf.pf_merged = false;
                if (merged && core.mshr.active && core.mshr.line == m.line) {
                    core.pf.record_use();
                    auto& way = core.sets[m.line & 15u][w];
                    way.pf_untested = false;
                    way.rrpv = 0;
                    if (core.mshr.is_store_drain) {
                        core.mshr.is_upgrade = true;
                        core.mshr.req_sent = false;
                    } else {
                        core.next_lsu_resp_valid = true;
                        core.next_lsu_resp_val = read_from_line(way.data, core.mshr.addr, core.mshr.op);
                        if (core.mshr.is_lrw) {
                            core.resv_valid = true; core.resv_line = m.line;
                            core.pend_lrw_reg = true; core.pend_lrw_reg_line = m.line;
                        }
                        core.mshr.active = false;
                    }
                }
            } else if (core.mshr.active && core.mshr.line == m.line) {
                u8 s = m.line & 15u;
                if (m.kind == MSG_SCW_FAIL) {
                    core.next_lsu_resp_valid = true;
                    core.next_lsu_resp_val = 1;
                    core.resv_valid = false;
                    if (core.scw_fail_cnt < 15) ++core.scw_fail_cnt;
                    core.lrw_backoff = static_cast<u8>(std::min<int>(32, 1 << std::min<int>(5, core.scw_fail_cnt)));
                    backoff_set_this_tick = true;
                    core.mshr.active = false;
                } else if (m.kind == MSG_SCW_OK) {
                    int w = core.find_way(m.line);
                    if (w >= 0) {
                        auto& way = core.sets[s][w];
                        way.state = L1_M;
                        way.rrpv = 0;
                        u8 off = core.mshr.addr & 12u;
                        for (int b = 0; b < 4; ++b)
                            way.data[off + b] = static_cast<u8>((core.mshr.store_val >> (8 * b)) & 0xFFu);
                    }
                    core.resv_valid = false;
                    core.scw_fail_cnt = 0;
                    core.lrw_backoff = 0;
                    core.next_lsu_resp_valid = true;
                    core.next_lsu_resp_val = 0;
                    core.mshr.active = false;
                } else if (m.kind == MSG_UPG_OK) {
                    int w = core.find_way(m.line);
                    if (w >= 0 && !core.sb.empty()) {
                        apply_sb(core.sets[s][w], core.sb.front());
                        core.sb.pop_front();
                    }
                    core.mshr.active = false;
                } else {
                    L1State st = (m.kind == MSG_DATA_M) ? L1_M : ((m.kind == MSG_DATA_E) ? L1_E : L1_S);
                    int w = install_l1_line(m.line, st, m.data, false);
                    auto& way = core.sets[s][w];
                    if (core.mshr.is_store_drain) {
                        if (!core.sb.empty()) {
                            apply_sb(way, core.sb.front());
                            core.sb.pop_front();
                        }
                    } else if (core.mshr.is_scw) {
                        core.next_lsu_resp_valid = true;
                        core.next_lsu_resp_val = 1;
                    } else {
                        core.next_lsu_resp_valid = true;
                        core.next_lsu_resp_val = read_from_line(way.data, core.mshr.addr, core.mshr.op);
                        if (core.mshr.is_lrw) {
                            core.resv_valid = true;
                            core.resv_line = m.line;
                        }
                    }
                    core.mshr.active = false;
                }
            }
            return true;
        };

        if (!port_used) {
            if (try_vc2_fill(true)) port_used = true;
        }

        // Update SB urgent watermark hysteresis (high = 4, low = 1 — verified by Batch 11!)
        if (core.sb.size() >= 4) core.sb_urgent = true;
        else if (core.sb.size() <= 1) core.sb_urgent = false;

        auto trigger_prefetch_train = [&](u16 miss_line) {
            bool e1 = false, e2 = false;
            u16 l1 = 0, l2 = 0;
            core.pf.train(miss_line, e1, l1, e2, l2);
            if (e1 && !core.pf.pf_active) {
                if (core.find_way(l1) < 0 && (!core.vlat.valid || core.vlat.line != l1)) {
                    core.pf.pf_active = true;
                    core.pf.pf_line = l1;
                    core.pf.pf_merged = false;
                    core.pf_req_queued = true;
                    core.pf.record_issue();
                }
            }
            if (e2) {
                core.pf.pend2_valid = true;
                core.pf.pend2_line = l2;
            }
        };

        auto try_sb_drain = [&]() -> bool {
            if (core.sb.empty() || core.mshr.active) return false;
            const auto& e = core.sb.front();
            u16 line = (e.addr >> 4) & 0xFFFu;
            u8 s = line & 15u;
            int w = core.find_way(line);
            if (w >= 0 && (core.sets[s][w].state == L1_E || core.sets[s][w].state == L1_M)) {
                apply_sb(core.sets[s][w], e);
                core.sb.pop_front();
                return true;
            }
            // Need upgrade (S) or GETM (I)
            core.mshr = L1DemandMshr{};
            core.mshr.active = true;
            core.mshr.is_store_drain = true;
            core.mshr.line = line;
            core.mshr.addr = e.addr;
            if (w >= 0 && core.sets[s][w].state == L1_S) {
                core.mshr.is_upgrade = true;
            } else {
                // Check demand merge with active prefetch; only train on non-merged store miss (P155!)
                if (core.pf.pf_active && core.pf.pf_line == line) {
                    core.pf.pf_merged = true;
                    core.mshr.req_sent = true; // wait for pf to fill, then upgrade
                } else {
                    if (!prepare_miss_way(line)) { core.mshr.active = false; return false; }
                    trigger_prefetch_train(line);
                }
            }
            return true;
        };

        // Priority 3: Urgent SB drain (does not block a store posting into an available SB slot)
        bool skid_can_post_store = !core.skid.empty() && !core.lsu_resp_valid && !core.next_lsu_resp_valid
                                   && is_store_op(core.skid.front().op) && core.sb.size() < 6;
        if (!port_used && core.sb_urgent && !skid_can_post_store) {
            if (try_sb_drain()) port_used = true;
        }

        // Priority 4: Demand request from skid buffer
        if (!port_used && !core.skid.empty() && !core.lsu_resp_valid && !core.next_lsu_resp_valid) {
            const auto& req = core.skid.front();
            if (req.op == OP_FENCE) {
                if (core.sb.empty() && !core.mshr.active && !core.pf.pf_active) {
                    core.next_lsu_resp_valid = true;
                    core.next_lsu_resp_val = 0;
                    core.skid.pop_front();
                    port_used = true;
                } else if (!core.sb.empty()) {
                    // FENCE forces urgent drain!
                    if (try_sb_drain()) port_used = true;
                }
            } else if (is_store_op(req.op)) {
                if (core.sb.size() < 6) {
                    SbEntry se{};
                    se.addr = req.addr & 0xFFFCu;
                    if (req.op == OP_STW) {
                        se.data = req.store_val;
                        se.mask = 0xFu;
                    } else {
                        u16 ha = req.addr & 0xFFFEu;
                        if (ha & 2u) {
                            se.data = (req.store_val & 0xFFFFu) << 16;
                            se.mask = 0xCu;
                        } else {
                            se.data = req.store_val & 0xFFFFu;
                            se.mask = 0x3u;
                        }
                    }
                    core.sb.push_back(se);
                    if (core.sb.size() >= 4) core.sb_urgent = true;
                    core.next_lsu_resp_valid = true;
                    core.next_lsu_resp_val = 0;
                    core.skid.pop_front();
                    port_used = true;
                }
            } else if (req.op == OP_LRW) {
                // LRW orders prior buffered stores AND waits for backoff timer!
                if (!core.sb.empty()) {
                    if (try_sb_drain()) port_used = true;
                } else if (!core.mshr.active && core.lrw_backoff == 0) {
                    u16 line = (req.addr >> 4) & 0xFFFu;
                    u8 s = line & 15u;
                    int w = core.find_way(line);
                    if (w >= 0) {
                        auto& way = core.sets[s][w];
                        way.rrpv = 0;
                        if (way.pf_untested) { way.pf_untested = false; core.pf.record_use(); }
                        core.resv_valid = true;
                        core.resv_line = line;
                        core.pend_lrw_reg = true;
                        core.pend_lrw_reg_line = line;
                        core.next_lsu_resp_valid = true;
                        core.next_lsu_resp_val = read_from_line(way.data, req.addr, OP_LRW);
                        core.skid.pop_front();
                        port_used = true;
                    } else if (core.vlat.valid && core.vlat.line == line) {
                        // Snoopable dirty victim latch! Wait for WB ack to keep simple/safe
                    } else {
                        bool merges_pf = (core.pf.pf_active && core.pf.pf_line == line);
                        if (!merges_pf && !prepare_miss_way(line)) {
                            // Wait for dirty victim latch to clear
                        } else {
                            core.mshr = L1DemandMshr{};
                            core.mshr.active = true;
                            core.mshr.is_lrw = true;
                            core.mshr.line = line;
                            core.mshr.addr = req.addr;
                            core.mshr.op = OP_LRW;
                            if (merges_pf) {
                                core.pf.pf_merged = true;
                                core.mshr.req_sent = true;
                            }
                            // NOTE: LRW does NOT train stride prefetcher (P156!)
                            core.skid.pop_front();
                            port_used = true;
                        }
                    }
                }
            } else if (req.op == OP_SCW) {
                // SCW orders prior buffered stores!
                if (!core.sb.empty()) {
                    if (try_sb_drain()) port_used = true;
                } else if (!core.mshr.active) {
                    u16 line = (req.addr >> 4) & 0xFFFu;
                    u8 s = line & 15u;
                    int w = core.find_way(line);
                    if (!core.resv_valid || core.resv_line != line || w < 0) {
                        // Local SCW failure!
                        core.resv_valid = false;
                        if (core.scw_fail_cnt < 15) ++core.scw_fail_cnt;
                        core.lrw_backoff = static_cast<u8>(std::min<int>(32, 1 << std::min<int>(5, core.scw_fail_cnt)));
                        backoff_set_this_tick = true;
                        core.next_lsu_resp_valid = true;
                        core.next_lsu_resp_val = 1;
                        core.skid.pop_front();
                        port_used = true;
                    } else if (core.sets[s][w].state == L1_E || core.sets[s][w].state == L1_M) {
                        // Local exclusive/modified SCW success!
                        auto& way = core.sets[s][w];
                        way.state = L1_M;
                        way.rrpv = 0;
                        u8 off = req.addr & 12u;
                        for (int b = 0; b < 4; ++b)
                            way.data[off + b] = static_cast<u8>((req.store_val >> (8 * b)) & 0xFFu);
                        core.resv_valid = false;
                        core.scw_fail_cnt = 0;
                        core.lrw_backoff = 0;
                        dir.resv[cid].valid = false;
                        dir.resv[cid].lease = 0;
                        dir.resv[cid].starv = 0;
                        core.next_lsu_resp_valid = true;
                        core.next_lsu_resp_val = 0;
                        core.skid.pop_front();
                        port_used = true;
                    } else {
                        // Shared copy -> directory upgrade with peer invalidations!
                        core.mshr = L1DemandMshr{};
                        core.mshr.active = true;
                        core.mshr.is_scw = true;
                        core.mshr.is_upgrade = true;
                        core.mshr.line = line;
                        core.mshr.addr = req.addr;
                        core.mshr.op = OP_SCW;
                        core.mshr.store_val = req.store_val;
                        core.skid.pop_front();
                        port_used = true;
                    }
                }
            } else { // Ordinary LDW / LDH
                u16 waddr = req.addr & 0xFFFCu;
                u8 req_mask = (req.op == OP_LDW) ? 0xFu : ((req.addr & 2u) ? 0xCu : 0x3u);
                // Check SB youngest-to-oldest for full-coverage forward vs partial overlap
                int ov_idx = -1;
                for (int i = static_cast<int>(core.sb.size()) - 1; i >= 0; --i) {
                    if (core.sb[i].addr == waddr && (core.sb[i].mask & req_mask) != 0) {
                        ov_idx = i;
                        break;
                    }
                }
                if (ov_idx >= 0) {
                    if ((core.sb[ov_idx].mask & req_mask) == req_mask) {
                        // Full-coverage forward!
                        u32 v = core.sb[ov_idx].data;
                        if (req.op == OP_LDH) v = (req.addr & 2u) ? ((v >> 16) & 0xFFFFu) : (v & 0xFFFFu);
                        core.next_lsu_resp_valid = true;
                        core.next_lsu_resp_val = v;
                        core.skid.pop_front();
                        port_used = true;
                    } else {
                        // Partial overlap: drain SB!
                        if (try_sb_drain()) port_used = true;
                    }
                } else if (!core.mshr.active) {
                    u16 line = (req.addr >> 4) & 0xFFFu;
                    u8 s = line & 15u;
                    int w = core.find_way(line);
                    if (w >= 0) {
                        auto& way = core.sets[s][w];
                        way.rrpv = 0;
                        if (way.pf_untested) { way.pf_untested = false; core.pf.record_use(); }
                        core.next_lsu_resp_valid = true;
                        core.next_lsu_resp_val = read_from_line(way.data, req.addr, req.op);
                        core.skid.pop_front();
                        port_used = true;
                    } else if (core.vlat.valid && core.vlat.line == line) {
                        // Hit in snoopable dirty victim latch!
                        core.next_lsu_resp_valid = true;
                        core.next_lsu_resp_val = read_from_line(core.vlat.data, req.addr, req.op);
                        core.skid.pop_front();
                        port_used = true;
                    } else {
                        bool merges_pf = (core.pf.pf_active && core.pf.pf_line == line);
                        if (!merges_pf && !prepare_miss_way(line)) {
                            // Wait for dirty victim latch to clear
                        } else {
                            // L1 demand miss!
                            core.mshr = L1DemandMshr{};
                            core.mshr.active = true;
                            core.mshr.line = line;
                            core.mshr.addr = req.addr;
                            core.mshr.op = req.op;
                            if (merges_pf) {
                                core.pf.pf_merged = true;
                                core.mshr.req_sent = true;
                            } else {
                                trigger_prefetch_train(line);
                            }
                            core.skid.pop_front();
                            port_used = true;
                        }
                    }
                }
            }
        }

        // Priority 5: Background SB drain
        if (!port_used && !core.sb.empty()) {
            if (try_sb_drain()) port_used = true;
        }

        // Decrement LRW backoff timer at end of tick (unless freshly loaded on this tick)
        if (!backoff_set_this_tick && core.lrw_backoff > 0) --core.lrw_backoff;
    }

    // Core 5-stage pipeline: Phase 1 (retire W & submit new DIV requests before divider.step)
    void retire_core_w(Core& core, u32 tick) {
        if (!core.active) return;
        if (core.W.valid) {
            if (!core.W.loaded) {
                exec_error = true;
                core.active = false;
                return;
            }
            if (core.W.rd != 0) core.regs[core.W.rd] = core.W.result;
            core.arch_pc = core.W.next_pc;
            ++core.retired;
            if ((core.retired & 127u) == 0) {
                CkptRecord rec{};
                rec.core = core.id;
                rec.idx = (core.retired / 128u) - 1u;
                rec.dt = tick - core.last_ckpt_tick;
                rec.digest = reg_digest(core.regs, core.arch_pc);
                records.push_back(rec);
                core.last_ckpt_tick = tick;
            }
            if (core.retired >= target_ops) {
                core.total_ticks = tick;
                core.active = false;
                core.D = core.E = core.M = core.W = PipeInsn{};
                return;
            }
        }
    }

    void submit_core_div(Core& core) {
        if (!core.active) return;
        bool m_busy = core.M.valid && is_mem_op(core.M.op) && !core.M.mem_done
                      && !(core.M.mem_sent && core.lsu_resp_valid);
        if (!m_busy && core.E.valid && is_div_op(core.E.op) && !core.E.div_sent) {
            auto resolve_op = [&](u8 r) -> u32 {
                if (r == 0) return 0;
                if (r == 15) return core.id;
                if (core.M.valid && core.M.rd == r && core.M.result_ready) return core.M.result;
                return core.read_reg(r);
            };
            core.E.val_a = resolve_op(core.E.ra);
            core.E.val_b = resolve_op(core.E.rb);
            divider.req_valid[core.id] = true;
            divider.req_x[core.id] = core.E.val_a;
            divider.req_y[core.id] = core.E.val_b;
            divider.req_is_rem[core.id] = (core.E.op == OP_REMU);
            divider.req_iters[core.id] = div_iters(core.E.val_a, core.E.val_b);
            core.E.div_sent = true;
        }
    }

    // Core 5-stage pipeline: Phase 2 (after divider.step, consume div_resp_ready & advance)
    void step_core_pipe(Core& core) {
        if (!core.active) return;

        // 2. Check M stage completion (memory response or EX2 stage 2)
        bool m_stall = false;
        if (core.M.valid) {
            if (is_mem_op(core.M.op)) {
                if (!core.M.mem_sent) {
                    if (core.skid.size() + core.next_skid.size() < 2) {
                        LsuReq lr{};
                        lr.op = core.M.op;
                        lr.addr = core.M.eff_addr;
                        lr.store_val = core.M.val_b;
                        core.next_skid.push_back(lr);
                        core.M.mem_sent = true;
                    }
                    m_stall = true;
                } else if (!core.M.mem_done) {
                    if (core.lsu_resp_valid) {
                        core.lsu_resp_valid = false;
                        core.M.result = core.lsu_resp_val;
                        core.M.result_ready = true;
                        core.M.mem_done = true;
                    } else {
                        m_stall = true;
                    }
                }
            } else if (is_ex2_op(core.M.op)) {
                u32 x = core.M.val_a, y = core.M.val_b;
                switch (core.M.op) {
                    case OP_SHADD:  core.M.result = (x << 2) + y; break;
                    case OP_ROTXOR: core.M.result = ((x >> 7) | (x << 25)) ^ y; break;
                    case OP_MUL16:  core.M.result = (x & 0xFFFFu) * (y & 0xFFFFu); break;
                    case OP_SRLV:   core.M.result = x >> (y & 31u); break;
                    default: break;
                }
                core.M.result_ready = true;
            }
        }

        // 3. E stage execution & bypass resolution (M->E; W already retired into regs!)
        auto resolve_op = [&](u8 r) -> u32 {
            if (r == 0) return 0;
            if (r == 15) return core.id;
            if (core.M.valid && core.M.rd == r && core.M.result_ready) return core.M.result;
            return core.read_reg(r);
        };

        bool e_stall = m_stall;
        bool redirect = false;
        u16 redirect_pc = 0;

        if (core.E.valid) {
            if (!core.E.div_sent) {
                core.E.val_a = resolve_op(core.E.ra);
                core.E.val_b = resolve_op(core.E.rb);
            }
            u32 x = core.E.val_a, y = core.E.val_b;
            core.E.next_pc = static_cast<u16>((core.E.pc + 1u) & 0x3FFu);

            if (is_div_op(core.E.op)) {
                if (!core.E.div_done) {
                    if (core.div_resp_ready) {
                        core.div_resp_ready = false;
                        core.E.result = core.div_resp_val;
                        core.E.result_ready = true;
                        core.E.div_done = true;
                    } else {
                        e_stall = true;
                    }
                }
            } else if (!e_stall) {
                switch (core.E.op) {
                    case OP_ADD:  core.E.result = x + y; core.E.result_ready = true; break;
                    case OP_SUB:  core.E.result = x - y; core.E.result_ready = true; break;
                    case OP_AND:  core.E.result = x & y; core.E.result_ready = true; break;
                    case OP_OR:   core.E.result = x | y; core.E.result_ready = true; break;
                    case OP_XOR:  core.E.result = x ^ y; core.E.result_ready = true; break;
                    case OP_SLT:  core.E.result = (static_cast<i32>(x) < static_cast<i32>(y)) ? 1u : 0u; core.E.result_ready = true; break;
                    case OP_ADDI: core.E.result = x + static_cast<u32>(core.E.imm); core.E.result_ready = true; break;
                    case OP_LUI:  core.E.result = static_cast<u32>(core.E.imm) << 16; core.E.result_ready = true; break;
                    case OP_SHADD: case OP_ROTXOR: case OP_MUL16: case OP_SRLV:
                        core.E.result_ready = false; break;
                    case OP_LDW: case OP_LRW: case OP_STW: case OP_SCW:
                        core.E.eff_addr = static_cast<u16>((x + static_cast<u32>(core.E.imm)) & 0xFFFCu);
                        core.E.result_ready = false; break;
                    case OP_LDH: case OP_STH:
                        core.E.eff_addr = static_cast<u16>((x + static_cast<u32>(core.E.imm)) & 0xFFFEu);
                        core.E.result_ready = false; break;
                    case OP_FENCE:
                        core.E.result_ready = false; break;
                    case OP_BEQ: case OP_BNE: case OP_BLTU: case OP_JMP: case OP_CALL: case OP_RET: {
                        bool actual_taken = false;
                        u16 actual_target = core.E.next_pc;
                        if (core.E.op == OP_BEQ) { actual_taken = (x == y); actual_target = core.E.target; }
                        else if (core.E.op == OP_BNE) { actual_taken = (x != y); actual_target = core.E.target; }
                        else if (core.E.op == OP_BLTU) { actual_taken = (x < y); actual_target = core.E.target; }
                        else if (core.E.op == OP_JMP) { actual_taken = true; actual_target = core.E.target; }
                        else if (core.E.op == OP_CALL) {
                            actual_taken = true; actual_target = core.E.target;
                            core.E.result = core.E.next_pc; core.E.result_ready = true;
                        } else if (core.E.op == OP_RET) {
                            actual_taken = true; actual_target = static_cast<u16>(x & 0x3FFu);
                        }
                        if (actual_taken) core.E.next_pc = actual_target;

                        // Train branch predictor & BTB
                        u16 bpc = core.E.pc;
                        if (is_cond_br(core.E.op)) {
                            u8 h = core.E.snap_gh;
                            bool bim_p = false, gsh_p = false;
                            core.bp.predict_dir(bpc, h, bim_p, gsh_p);
                            bool bim_ok = (bim_p == actual_taken);
                            bool gsh_ok = (gsh_p == actual_taken);
                            if (bim_ok != gsh_ok) {
                                u8& ch = core.bp.chooser[h & 63u];
                                if (gsh_ok) { if (ch < 3) ++ch; }
                                else        { if (ch > 0) --ch; }
                            }
                            u8& bm = core.bp.bimodal[bpc & 63u];
                            if (actual_taken) { if (bm < 3) ++bm; } else { if (bm > 0) --bm; }
                            u8& gs = core.bp.gshare[(bpc & 255u) ^ h];
                            if (actual_taken) { if (gs < 3) ++gs; } else { if (gs > 0) --gs; }
                            if (actual_taken) {
                                auto& be = core.bp.btb[bpc & 15u];
                                be.valid = true; be.tag = (bpc >> 4) & 0x3Fu;
                                be.target = actual_target; be.type = BTB_BR;
                            }
                        } else {
                            auto& be = core.bp.btb[bpc & 15u];
                            be.valid = true; be.tag = (bpc >> 4) & 0x3Fu;
                            be.target = actual_target;
                            be.type = (core.E.op == OP_JMP) ? BTB_JMP
                                    : (core.E.op == OP_CALL) ? BTB_CALL : BTB_RET;
                        }

                        // Check misprediction -> redirect & rollback speculative GH and RAS!
                        bool mispred = (actual_taken != core.E.pred_taken)
                                    || (actual_taken && actual_target != core.E.pred_target);
                        if (mispred) {
                            redirect = true;
                            redirect_pc = core.E.next_pc;
                            // Rollback GH & RAS to post-this-instruction architectural state!
                            if (is_cond_br(core.E.op)) {
                                core.bp.gh = static_cast<u8>(((core.E.snap_gh << 1) | (actual_taken ? 1u : 0u)) & 0xFFu);
                                core.bp.ras = core.E.snap_ras;
                            } else if (core.E.op == OP_CALL) {
                                core.bp.gh = core.E.snap_gh;
                                core.bp.ras = core.E.snap_ras;
                                u16 ret_pc = static_cast<u16>((bpc + 1u) & 0x3FFu);
                                core.bp.ras.stack[core.bp.ras.top] = ret_pc;
                                core.bp.ras.top = static_cast<u8>((core.bp.ras.top + 1u) & 3u);
                                if (core.bp.ras.depth < 4) ++core.bp.ras.depth;
                            } else if (core.E.op == OP_RET) {
                                core.bp.gh = core.E.snap_gh;
                                core.bp.ras = core.E.snap_ras;
                                if (core.bp.ras.depth > 0) {
                                    core.bp.ras.top = static_cast<u8>((core.bp.ras.top + 3u) & 3u);
                                    --core.bp.ras.depth;
                                }
                            } else { // JMP
                                core.bp.gh = core.E.snap_gh;
                                core.bp.ras = core.E.snap_ras;
                            }
                        }
                        break;
                    }
                    default: break;
                }
            }
        }

        // 4. D stage scoreboard check (tracks destinations & readiness in E and M!)
        bool d_stall = e_stall;
        if (!d_stall && core.D.valid) {
            auto hazard = [&](u8 r) -> bool {
                if (r == 0 || r == 15) return false;
                if (core.E.valid && core.E.rd == r && !core.E.result_ready) return true;
                if (core.M.valid && core.M.rd == r && !core.M.result_ready) return true;
                return false;
            };
            if ((core.D.uses_a && hazard(core.D.ra)) || (core.D.uses_b && hazard(core.D.rb))) {
                d_stall = true;
            }
        }

        // 5. Advance pipeline registers
        PipeInsn next_W = m_stall ? PipeInsn{} : core.M;
        PipeInsn next_M = m_stall ? core.M : (e_stall ? PipeInsn{} : core.E);
        PipeInsn next_E{};
        PipeInsn next_D{};

        if (redirect) {
            // Flush speculative D and F, redirect fetch_pc!
            next_E = PipeInsn{};
            next_D = PipeInsn{};
            core.fetch_pc = redirect_pc;
        } else {
            if (e_stall) {
                next_E = core.E;
                next_D = core.D;
            } else if (d_stall) {
                next_E = PipeInsn{};
                next_D = core.D;
            } else {
                next_E = core.D;
                next_D = fetch_insn(core);
            }
        }

        core.W = next_W;
        core.M = next_M;
        core.E = next_E;
        core.D = next_D;
    }

    void drain_for_crc() {
        // 1. Dirty L2 lines
        for (int s = 0; s < 64; ++s) {
            for (int w = 0; w < 4; ++w) {
                const auto& way = dir.sets[s][w];
                if (way.valid && way.dirty) {
                    u16 line = static_cast<u16>((static_cast<u16>(way.tag) << 6) | s);
                    std::memcpy(&dram[line * 16u], way.data.data(), 16);
                }
            }
        }
        // 2. Ready WBB entries
        for (int i = 0; i < 4; ++i) {
            if (dir.wbb[i].valid && dir.wbb[i].ready) {
                std::memcpy(&dram[dir.wbb[i].line * 16u], dir.wbb[i].data.data(), 16);
            }
        }
        // 3. Pending MC writes
        for (const auto& q : mc.req_skid)
            if (q.is_write) std::memcpy(&dram[q.line * 16u], q.data.data(), 16);
        for (const auto& q : mc.queue)
            if (q.is_write) std::memcpy(&dram[q.line * 16u], q.data.data(), 16);
        // 4. L1 dirty victim latches
        for (int c = 0; c < 3; ++c) {
            if (cores[c].vlat.valid) {
                std::memcpy(&dram[cores[c].vlat.line * 16u], cores[c].vlat.data.data(), 16);
            }
        }
        // 5. Dirty L1 lines (M)
        for (int c = 0; c < 3; ++c) {
            for (int s = 0; s < 16; ++s) {
                for (int w = 0; w < 4; ++w) {
                    const auto& way = cores[c].sets[s][w];
                    if (way.state == L1_M) {
                        u16 line = static_cast<u16>((static_cast<u16>(way.tag) << 4) | s);
                        std::memcpy(&dram[line * 16u], way.data.data(), 16);
                    }
                }
            }
        }
        // 6. Un-drained Store Buffer entries (oldest to youngest)
        for (int c = 0; c < 3; ++c) {
            for (const auto& se : cores[c].sb) {
                for (int b = 0; b < 4; ++b) {
                    if (se.mask & (1u << b)) {
                        dram[se.addr + b] = static_cast<u8>((se.data >> (8 * b)) & 0xFFu);
                    }
                }
            }
        }
        mem_crc = crc32_bytes(dram.data(), dram.size());
    }

    bool execute_run(u32& elapsed_ticks) {
        dram = init_mem;
        for (int c = 0; c < 3; ++c) cores[c].reset(static_cast<u8>(c));
        divider.reset();
        fabric.reset();
        dir.reset();
        mc.reset();
        records.clear();
        totals = {0, 0, 0};
        mem_crc = 0;
        status_reg = 0;
        exec_error = false;

        bool all_done = false;
        for (u32 tick = 1; tick <= run_cap; ++tick) {
            // 1. Retire W stage for all cores
            for (int c = 0; c < 3; ++c) retire_core_w(cores[c], tick);
            if (exec_error) return false;

            if (!cores[0].active && !cores[1].active && !cores[2].active) {
                all_done = true;
                break;
            }

            // 2. Submit new DIV requests from E stage, then step shared divider
            for (int c = 0; c < 3; ++c) submit_core_div(cores[c]);
            divider.step(cores);

            // 3. Advance core pipelines (consume div_resp_ready & lsu_resp_valid, push next_skid)
            for (int c = 0; c < 3; ++c) step_core_pipe(cores[c]);

            // 4. Advance memory hierarchy (all inter-module handoffs strictly registered!)
            //    fabric.step() moves existing sq (from prior ticks) -> next_rx
            fabric.step();
            //    L1 caches read skid & rx, write next_lsu_resp & sq
            for (int c = 0; c < 3; ++c) step_core_l1(cores[c]);
            //    Directory reads rx & mc.resp_skid, writes sq & mc.next_req_skid
            dir.step(fabric, mc);
            //    Memory Controller reads req_skid, writes next_resp_skid
            mc.step(tick, dram);

            // 5. Commit all inter-module edge registers for tick + 1
            fabric.commit();
            mc.commit();
            for (int c = 0; c < 3; ++c) {
                while (!cores[c].next_skid.empty()) {
                    cores[c].skid.push_back(cores[c].next_skid.front());
                    cores[c].next_skid.pop_front();
                }
                if (cores[c].next_lsu_resp_valid) {
                    cores[c].lsu_resp_valid = true;
                    cores[c].lsu_resp_val = cores[c].next_lsu_resp_val;
                    cores[c].next_lsu_resp_valid = false;
                }
            }
        }

        // Sort checkpoint records in ascending (core, idx) order
        std::sort(records.begin(), records.end(), [](const CkptRecord& a, const CkptRecord& b) {
            if (a.core != b.core) return a.core < b.core;
            return a.idx < b.idx;
        });

        if (all_done) {
            for (int c = 0; c < 3; ++c) totals[c] = cores[c].total_ticks;
            drain_for_crc();
            status_reg = (1u << 16) | (static_cast<u32>(records.size()) & 0xFFFFu);
            elapsed_ticks = std::max({totals[0], totals[1], totals[2]});
        } else {
            status_reg = (2u << 16) | (static_cast<u32>(records.size()) & 0xFFFFu);
            elapsed_ticks = run_cap;
        }
        return true;
    }
};

// ---------------- DeviceVp TLM-2.0 Interface ----------------
DeviceVp::DeviceVp(sc_core::sc_module_name name)
    : sc_core::sc_module(name), impl_(std::make_unique<Impl>()) {
    socket.register_b_transport(this, &DeviceVp::transport);
}

DeviceVp::~DeviceVp() = default;

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    auto cmd = tx.get_command();
    u64 addr64 = tx.get_address();
    unsigned char* ptr = tx.get_data_ptr();

    if (cmd != tlm::TLM_READ_COMMAND && cmd != tlm::TLM_WRITE_COMMAND) {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    if (tx.get_byte_enable_ptr() != nullptr) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 || ptr == nullptr) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    if ((addr64 & 3u) != 0 || addr64 > 0x3FFFFu) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
    u32 addr = static_cast<u32>(addr64);

    auto read_le = [&]() -> u32 {
        return static_cast<u32>(ptr[0])
             | (static_cast<u32>(ptr[1]) << 8)
             | (static_cast<u32>(ptr[2]) << 16)
             | (static_cast<u32>(ptr[3]) << 24);
    };
    auto write_le = [&](u32 v) {
        ptr[0] = static_cast<unsigned char>(v & 0xFFu);
        ptr[1] = static_cast<unsigned char>((v >> 8) & 0xFFu);
        ptr[2] = static_cast<unsigned char>((v >> 16) & 0xFFu);
        ptr[3] = static_cast<unsigned char>((v >> 24) & 0xFFu);
    };

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        u32 val = read_le();
        if (addr < 0x03000u) {
            u32 c = addr >> 12;
            u32 idx = (addr & 0xFFFu) >> 2;
            impl_->imem[c][idx] = val;
            impl_->imem_loaded[c][idx] = true;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x10000u && addr < 0x20000u) {
            u32 a = addr - 0x10000u;
            impl_->init_mem[a + 0] = static_cast<u8>(val & 0xFFu);
            impl_->init_mem[a + 1] = static_cast<u8>((val >> 8) & 0xFFu);
            impl_->init_mem[a + 2] = static_cast<u8>((val >> 16) & 0xFFu);
            impl_->init_mem[a + 3] = static_cast<u8>((val >> 24) & 0xFFu);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x20000u) {
            impl_->target_ops = val & 0xFFFFu;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x20004u) {
            if (val & 1u) {
                u32 elapsed = 0;
                if (!impl_->execute_run(elapsed)) {
                    tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
                    return;
                }
                delay += sc_core::sc_time(static_cast<double>(elapsed) * 10.0, sc_core::SC_NS);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x2000Cu) {
            impl_->run_cap = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    } else {
        // READ
        if (addr == 0x20008u) {
            write_le(impl_->status_reg);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x2000Cu) {
            write_le(impl_->run_cap);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x20010u || addr == 0x20014u || addr == 0x20018u) {
            write_le(impl_->totals[(addr - 0x20010u) >> 2]);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x2001Cu) {
            write_le(impl_->mem_crc);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x30000u && addr < 0x30000u + 96u * 16u) {
            u32 off = addr - 0x30000u;
            u32 i = off >> 4;
            u32 field = (off & 15u) >> 2;
            u32 v = 0;
            if (i < impl_->records.size()) {
                const auto& r = impl_->records[i];
                if (field == 0) v = r.core & 3u;
                else if (field == 1) v = r.idx & 0xFFFFu;
                else if (field == 2) v = r.dt;
                else v = r.digest;
            }
            write_le(v);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
}
