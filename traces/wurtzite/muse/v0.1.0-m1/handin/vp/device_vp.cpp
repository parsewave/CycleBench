#include "device_vp.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

namespace {
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using i64 = int64_t;

constexpr u32 kLimit = 200000;
constexpr int kMaxRetire = 8192;

// DRAM timing parameters (cycles), initial estimates fitted to probes.
constexpr int kTRCD = 6;
constexpr int kTRP = 6;
constexpr int kCL = 6;
constexpr int kCWL = 3;
constexpr int kTRAS = 14;
constexpr int kTRC = 17;
constexpr int kTRRD_L = 4;
constexpr int kTRRD_S = 3;
constexpr int kTFAW = 28;
constexpr int kTCCD_L = 4;
constexpr int kTCCD_S = 2;
constexpr int kTRTP = 4;
constexpr int kTWR = 8;      // after write-data commit
constexpr int kTWTR = 9;    // write column -> read column (same group)
constexpr int kTWTR_S = 8;   // write column -> read column (diff group)
constexpr int kTRTW = 8;     // read column -> write column (same group)
constexpr int kTRTW_S = 4;   // read column -> write column (diff group)
constexpr int kAutoPre = 13; // cycles after a column command
constexpr int kWriteHigh = 8;
constexpr int kWriteLow = 2;
constexpr int kAgeThresh = 64;
constexpr int kTRFC = 16;
constexpr u64 kRefFirst = 142;
constexpr u64 kRefPeriod = 140;
constexpr int kHotThresh = 8;
constexpr int kHotDec = 4;
constexpr int kVictimDur = 7;

u32 enc_i(int imm, int rs1, int f3, int rd, int op) {
    return (u32(imm) << 20) | (u32(rs1) << 15) | (u32(f3) << 12) | (u32(rd) << 7) | u32(op);
}
u32 enc_r(int f7, int rs2, int rs1, int f3, int rd, int op) {
    return (u32(f7) << 25) | (u32(rs2) << 20) | (u32(rs1) << 15) | (u32(f3) << 12) | (u32(rd) << 7) | u32(op);
}
u32 enc_s(int imm, int rs2, int rs1, int f3) {
    u32 v = u32(imm);
    return ((v >> 5) << 25) | (u32(rs2) << 20) | (u32(rs1) << 15) | (u32(f3) << 12) | ((v & 31) << 7) | 0x23u;
}
u32 enc_b(int imm, int rs2, int rs1, int f3) {
    u32 v = u32(imm);
    return ((v & 0x1000) << 19) | ((v & 0x7e0) << 20) | (u32(rs2) << 20) | (u32(rs1) << 15) |
           (u32(f3) << 12) | ((v & 0x1e) << 7) | ((v & 0x800) >> 4) | 0x63u;
}
u32 enc_j(int imm, int rd) {
    u32 v = u32(imm);
    return ((v & 0x100000) << 11) | ((v & 0x7fe) << 20) | ((v & 0x800) << 9) | (v & 0xff000) |
           (u32(rd) << 7) | 0x6fu;
}
int sext(u32 v, int bits) {
    u32 m = 1u << (bits - 1);
    return int((v ^ m) - m);
}
// Expand a compact encoding; returns 0 if not a generated form.
u32 expand_compact(u32 h) {
    int q = int(h & 3);
    int f3 = int((h >> 13) & 7);
    const u32 nop = 0x00000013u;
    if (q == 0) {
        int base = 8 + int((h >> 7) & 7);
        int reg = 8 + int((h >> 2) & 7);
        int off = int(((h >> 10) & 7) << 3) | int(((h >> 6) & 1) << 2) | int(((h >> 5) & 1) << 6);
        if (f3 == 2) return enc_i(off, base, 2, reg, 0x03);       // c.lw
        if (f3 == 6) return enc_s(off, reg, base, 2);              // c.sw
        return 0;
    }
    if (q == 1) {
        if (f3 == 0 || f3 == 2) {                                  // c.addi / c.li
            int rd = int((h >> 7) & 31);
            int imm = sext(((h >> 12) & 1) << 5 | ((h >> 2) & 31), 6);
            if (rd == 0) return nop;
            if (f3 == 0) {
                if (imm == 0) return nop;
                return enc_i(imm, rd, 0, rd, 0x13);
            }
            return enc_i(imm, 0, 0, rd, 0x13);
        }
        if (f3 == 5) {                                             // c.j
            u32 d = 0;
            d |= ((h >> 12) & 1) << 11; d |= ((h >> 11) & 1) << 4;
            d |= ((h >> 10) & 1) << 9;  d |= ((h >> 9) & 1) << 8;
            d |= ((h >> 8) & 1) << 10;  d |= ((h >> 7) & 1) << 6;
            d |= ((h >> 6) & 1) << 7;   d |= ((h >> 5) & 1) << 3;
            d |= ((h >> 4) & 1) << 2;   d |= ((h >> 3) & 1) << 1;
            d |= ((h >> 2) & 1) << 5;
            return enc_j(sext(d, 12), 0);
        }
        if (f3 == 6 || f3 == 7) {                                  // c.beqz / c.bnez
            int rs1 = 8 + int((h >> 7) & 7);
            u32 d = 0;
            d |= ((h >> 12) & 1) << 8; d |= ((h >> 11) & 1) << 4;
            d |= ((h >> 10) & 1) << 3; d |= ((h >> 6) & 1) << 7;
            d |= ((h >> 5) & 1) << 6;  d |= ((h >> 4) & 1) << 2;
            d |= ((h >> 3) & 1) << 1;  d |= ((h >> 2) & 1) << 5;
            return enc_b(sext(d, 9), 0, rs1, f3 == 6 ? 0 : 1);
        }
        return 0;
    }
    if (q == 2 && f3 == 4) {                                       // c.mv / c.add
        int rd = int((h >> 7) & 31);
        int rs2 = int((h >> 2) & 31);
        if (rs2 == 0) return 0;
        if (rd == 0) return nop;
        int rs1 = (h & 0x1000) ? rd : 0;
        return enc_r(0, rs2, rs1, 0, rd, 0x33);
    }
    return 0;
}
} // namespace

struct DeviceVP::Impl {
    // Host-loaded state.
    std::array<std::array<u32, 4096>, 2> imem{};
    std::array<u32, 131072> dram{};

    struct Record { int core; int idx; u32 delta; u32 crc; };
    std::vector<Record> records;
    bool done = false;
    bool timeout = false;
    bool ran = false;

    u64 now = 0;

    enum class Path { Unmapped, Cached, Direct };

    struct Instr {
        u32 pc = 0, raw = 0, expanded = 0, predicted = 0;
        int len = 4;
        bool legal = false;
    };

    struct Exec {
        bool active = false;
        Instr ins;
        int stage = 0;       // 1 first cycle, 2 remaining, 3 wait data, 4 wait store/fence, 5 trap/halt pending
        int remaining = 0;
        int opcode = 0, f3 = 0, f7 = 0, rd = 0, rs1 = 0, rs2 = 0;
        int imm = 0;
        u32 a = 0, b = 0, result = 0, successor = 0, branch_target = 0;
        bool is_branch = false, taken = false, is_load = false, is_store = false;
        bool is_fence = false, is_fencei = false, is_ebreak = false, trap = false;
        bool writes_rd = false;
        u32 eff_addr = 0;
        int load_size = 0;   // bytes
        bool load_signed = false;
        u32 store_data_word = 0;
        u32 store_operand = 0;
        int store_be = 0;
        u32 loaded_word = 0;
    };

    struct StoreEntry {
        u32 word_addr = 0;   // effective aligned byte address
        u32 p = 0;
        Path path = Path::Unmapped;
        int be = 0;
        u32 data = 0;
    };

    struct LoadState {
        bool offer = false;      // waiting downstream acceptance
        bool inflight = false;   // accepted downstream, waiting response
        bool response = false;
        Path path = Path::Unmapped;
        u32 word_addr = 0, p = 0;
        int saved_be = 0;
        u32 saved_data = 0;
        u32 word = 0;
        int local_timer = 0;     // countdown for local/unmapped response
        int offer_timer = 0;
        int offer_age = 0;
    };

    struct Predictor {
        bool valid = false;
        u32 tag = 0, target = 0;
        bool taken = false;
    };

    struct Fetch {
        bool busy = false, stale = false, restart_blocked = false;
        int remaining = 0, phase = 1;
        u32 pc = 0;
        bool has_next = true;
        u32 next_pc = 0;
        std::deque<Instr> fifo;
    };

    struct Core {
        std::array<u32, 32> regs{};
        Fetch fetch;
        Exec exec;
        std::array<Predictor, 16> pred{};
        std::deque<StoreEntry> store_fifo;
        LoadState load;
        bool store_offer_active = false;
        bool halted = false;
        u32 crc_state = 0xffffffffu;
        int retire_count = 0;
        int ckpt_index = 0;
        u64 last_ckpt_time = 0;
    };
    std::array<Core, 2> cores;

    // Cache.
    struct Line {
        bool valid = false, dirty = false;
        u32 tag = 0;
        std::array<u32, 4> data{};
    };
    std::array<std::array<Line, 4>, 8> cache{};
    std::array<std::array<int, 3>, 8> plru{};

    struct CacheSlot {
        bool busy = false;
        bool is_store = false;
        int core = 0;
        u32 p = 0;
        int be = 0;
        u32 data = 0;
        int state = 0;       // 1 lookup, 2 wait refill, 3 relookup after refill of same line
        int timer = 0;
    };
    std::array<CacheSlot, 2> cache_slots;

    struct Refill {
        int state = 0;       // 0 idle,1 arbitrate,2 setup,3 offer,4 in queue,5 complete
        int timer = 0;
        int slot = 0, core = 0;
        int set = 0, way = 0;
        u32 tag = 0, line_p = 0;
        std::array<u32, 4> data{};
        int beats = 0;
        u64 txn_id = 0;
    } refill;
    int miss_turn = 0;

    struct WriteBack {
        bool busy = false;
        u32 line_p = 0;
        std::array<u32, 4> data{};
        int cursor = 0;
    } wb;
    // Controller port2 write staging.
    u32 stage_line_p = 0;
    std::array<u32, 4> stage_data{};
    int stage_count = 0;
    bool stage_offer = false;   // full staged line waiting admission

    // Memory controller / DRAM.
    struct Txn {
        u64 id = 0;
        int port = 0;        // 0,1 direct cores; 2 cache
        bool is_write = false;
        u32 p = 0;           // word address of first beat
        int burst = 1, beats_issued = 0;
        std::array<u32, 4> wdata{};
        std::array<int, 4> wbe{{15, 15, 15, 15}};
        int core = -1;       // direct load requester
        bool for_refill = false;
        int age = 0;
        u64 seq = 0;
        u64 admit_time = 0;
    };
    std::deque<Txn> ctrl_queue;
    u64 next_txn_id = 1, next_seq = 1;
    int admit_ptr = 0;
    int64_t burst_owner = -1;
    bool write_draining = false;

    struct Bank {
        bool open = false;
        int row = 0;
        u64 next_act = 0, next_pre = 0, next_col = 0;
        int idle_timer = 0;  // countdown to auto-precharge, 0 disabled
    };
    std::array<Bank, 4> banks;
    struct Hot { bool valid = false; int row = 0; int count = 0; };
    std::array<std::array<Hot, 4>, 4> hot{};
    struct Victim { int bank; int row; };
    std::deque<Victim> victim_queue;
    std::array<u64, 2> last_act_group{{0, 0}};
    bool have_act_group[2] = {false, false};
    std::deque<u64> act_history;
    std::array<u64, 2> last_col_group{{0, 0}};
    bool have_col_group[2] = {false, false};
    std::array<u64, 2> last_ref_group{{0, 0}};
    bool have_ref_group[2] = {false, false};
    std::array<u64, 4> last_ref_bank{{0, 0, 0, 0}};
    bool have_ref_bank[4] = {false, false, false, false};
    u64 next_rd_time = 0, next_wr_time = 0;
    u64 wr_rd_same[2] = {0,0}, wr_rd_cross[2] = {0,0};
    u64 rd_wr_same[2] = {0,0}, rd_wr_cross[2] = {0,0};
    bool bus_used = false;
    bool power_down = false;
    int pd_idle = 0;
    u64 wake_until = 0;
    int ref_remaining = 0;
    int ref_debt = 0;
    u64 ref_drain_until = 0;
    u64 ref_snapshot_start = 0;
    bool ref_forced = false;
    u64 ref_grace_until = 0;
    int ref_cursor = 0;
    u64 next_ref_event = kRefFirst;
    bool ref_pause_applied = false;

    struct DataEvent {
        u64 time = 0, txn_id = 0;
        int beat = 0;
        bool is_write = false;
        u32 p = 0, value = 0;
        int be = 15;
        int core = -1;
        bool for_refill = false;
    };
    std::vector<DataEvent> data_events;

    // Per-tick controller offers.
    struct PortOffer {
        bool present = false;
        Txn txn;
        int kind = 0; // 0 direct load,1 direct store,2 refill,3 staged write
        int core = -1;
    };
    std::array<PortOffer, 3> offers;

    void reset_all() {
        for (auto& m : imem) m.fill(0);
        dram.fill(0);
        reset_run_state();
    }
    void reset_run_state() {
        records.clear();
        done = false; timeout = false; ran = false;
        now = 0;
        cores = std::array<Core, 2>{};
        cache = decltype(cache){};
        plru = decltype(plru){};
        cache_slots = decltype(cache_slots){};
        refill = Refill{};
        miss_turn = 0;
        wb = WriteBack{};
        stage_count = 0; stage_offer = false;
        ctrl_queue.clear();
        next_txn_id = 1; next_seq = 1; admit_ptr = 0; burst_owner = -1;
        write_draining = false;
        banks = decltype(banks){};
        hot = decltype(hot){}; victim_queue.clear();
        last_act_group = {{0, 0}}; have_act_group[0] = have_act_group[1] = false;
        act_history.clear();
        last_col_group = {{0, 0}}; have_col_group[0] = have_col_group[1] = false;
        last_ref_group = {{0, 0}}; have_ref_group[0] = have_ref_group[1] = false; last_ref_bank = {{0, 0, 0, 0}}; have_ref_bank[0]=have_ref_bank[1]=have_ref_bank[2]=have_ref_bank[3]=false;
        next_rd_time = 0; next_wr_time = 0; wr_rd_same[0]=wr_rd_same[1]=wr_rd_cross[0]=wr_rd_cross[1]=0; rd_wr_same[0]=rd_wr_same[1]=rd_wr_cross[0]=rd_wr_cross[1]=0; bus_used = false;
        power_down = false; pd_idle = 0; wake_until = 0;
        ref_remaining = 0; ref_debt = 0; ref_drain_until = 0; ref_snapshot_start = 0; ref_forced = false; ref_grace_until = 0; ref_cursor = 0; next_ref_event = kRefFirst; ref_pause_applied = false;
        data_events.clear();
        offers = decltype(offers){};
    }

    static Path path_of(u32 addr, u32* p_out) {
        u32 nib = addr >> 28;
        u32 w = (addr >> 2) & 0xffffu;
        if (nib == 1) { *p_out = w; return Path::Cached; }
        if (nib == 2) { *p_out = 0x10000u | w; return Path::Direct; }
        *p_out = w;
        return Path::Unmapped;
    }
    static int bank_of(u32 p) { return int((p >> 6) & 3); }
    static int row_of(u32 p) { return int((p >> 8) & 0x1ff); }
    static int group_of(int bank) { return bank >> 1; }

    void crc_feed(Core& c, u32 word) {
        u32 s = c.crc_state;
        for (int i = 0; i < 4; ++i) {
            s ^= (word >> (8 * i)) & 0xffu;
            for (int k = 0; k < 8; ++k) {
                u32 bit = s & 1u;
                s >>= 1;
                if (bit) s ^= 0xedb88320u;
            }
        }
        c.crc_state = s;
    }

    Instr fetch_instr_word(int core, u32 pc) const {
        Instr ins;
        ins.pc = pc;
        u32 widx = (pc >> 2) & 4095u;
        u32 word = imem[core][widx];
        u32 half = (pc & 2) ? (word >> 16) : (word & 0xffffu);
        if ((half & 3) != 3) {
            ins.len = 2;
            ins.raw = half;
            ins.expanded = expand_compact(half);
            ins.legal = ins.expanded != 0;
        } else {
            ins.len = 4;
            if (pc & 2) {
                u32 hi = imem[core][(widx + 1) & 4095u] & 0xffffu;
                ins.raw = half | (hi << 16);
            } else {
                ins.raw = word;
            }
            ins.expanded = ins.raw;
            ins.legal = true; // validated at execute decode
        }
        return ins;
    }
    bool fetch_needs_second(int core, u32 pc) const {
        u32 word = imem[core][(pc >> 2) & 4095u];
        u32 half = (pc & 2) ? (word >> 16) : (word & 0xffffu);
        return (pc & 2) && ((half & 3) == 3);
    }

    void flush_fetch(Core& c, u32 target, bool mismatch = false) {
        bool had_target = false;
        for (auto& ins : c.fetch.fifo) if (ins.pc == target) had_target = true;
        c.fetch.fifo.clear();
        c.fetch.next_pc = target;
        c.fetch.has_next = true;
        if (c.fetch.busy) c.fetch.stale = true; else if (had_target && mismatch) c.fetch.restart_blocked = true;
    }

    void step_fetch(int ci) {
        Core& c = cores[ci];
        Fetch& f = c.fetch;
        if (c.halted) { f.busy = false; f.fifo.clear(); return; }
        if (f.busy) {
            if (--f.remaining == 0) {
                if (f.phase == 1 && fetch_needs_second(ci, f.pc)) {
                    f.phase = 2; f.remaining = 2;
                } else {
                    f.busy = false;
                    if (f.stale) {
                        f.stale = false;
                        // next_pc already set to the redirect target; a new
                        // fetch may start below in this same tick.
                    } else {
                        Instr ins = fetch_instr_word(ci, f.pc);
                        u32 predicted = ins.pc + u32(ins.len);
                        if (ins.legal && (ins.expanded & 0x7fu) == 0x63u) {
                            const Predictor& e = c.pred[(ins.pc >> 1) & 15u];
                            if (e.valid && e.tag == ins.pc && e.taken) predicted = e.target;
                        }
                        ins.predicted = predicted;
                        f.fifo.push_back(ins);
                        f.next_pc = predicted;
                        f.has_next = true;
                    }
                }
            }
        }
    }
    void step_fetch_start(int ci) {
        Core& c = cores[ci];
        Fetch& f = c.fetch;
        if (c.halted) return;
        if (f.restart_blocked) { f.restart_blocked = false; return; }
        if (!f.busy && !f.stale && f.has_next && int(f.fifo.size()) < 4) {
            f.busy = true; f.phase = 1; f.remaining = 2; f.pc = f.next_pc;
        }
    }

    // Returns false if the encoding is illegal.
    bool decode_exec(Core& c, Exec& e) {
        u32 v = e.ins.expanded;
        e.opcode = int(v & 0x7f);
        e.rd = int((v >> 7) & 31);
        e.f3 = int((v >> 12) & 7);
        e.rs1 = int((v >> 15) & 31);
        e.rs2 = int((v >> 20) & 31);
        e.f7 = int((v >> 25) & 0x7f);
        e.a = c.regs[e.rs1];
        e.b = c.regs[e.rs2];
        e.successor = e.ins.pc + u32(e.ins.len);
        if (!e.ins.legal) return false;
        int imm_i = sext(v >> 20, 12);
        switch (e.opcode) {
        case 0x37: e.result = v & 0xfffff000u; e.writes_rd = true; return true;
        case 0x17: e.result = e.ins.pc + (v & 0xfffff000u); e.writes_rd = true; return true;
        case 0x6f: {
            u32 d = ((v >> 31) & 1) << 20 | ((v >> 12) & 0xff) << 12 | ((v >> 20) & 1) << 11 | ((v >> 21) & 0x3ff) << 1;
            e.imm = sext(d, 21);
            e.result = e.successor; e.writes_rd = true;
            e.successor = e.ins.pc + u32(e.imm);
            return true; }
        case 0x67:
            if (e.f3 != 0) return false;
            e.imm = imm_i; e.result = e.successor; e.writes_rd = true;
            e.successor = (e.a + u32(e.imm)) & ~1u;
            return true;
        case 0x63: {
            if (!(e.f3 == 0 || e.f3 == 1 || e.f3 >= 4)) return false;
            u32 d = ((v >> 31) & 1) << 12 | ((v >> 7) & 1) << 11 | ((v >> 25) & 0x3f) << 5 | ((v >> 8) & 0xf) << 1;
            e.imm = sext(d, 13);
            e.is_branch = true;
            e.branch_target = e.ins.pc + u32(e.imm);
            bool t = false;
            switch (e.f3) {
            case 0: t = e.a == e.b; break;
            case 1: t = e.a != e.b; break;
            case 4: t = i32(e.a) < i32(e.b); break;
            case 5: t = i32(e.a) >= i32(e.b); break;
            case 6: t = e.a < e.b; break;
            default: t = e.a >= e.b; break;
            }
            e.taken = t;
            e.successor = t ? e.branch_target : e.successor;
            return true; }
        case 0x03: {
            if (!(e.f3 == 0 || e.f3 == 1 || e.f3 == 2 || e.f3 == 4 || e.f3 == 5)) return false;
            e.imm = imm_i; e.is_load = true; e.writes_rd = true;
            e.eff_addr = e.a + u32(e.imm);
            e.load_size = (e.f3 == 0 || e.f3 == 4) ? 1 : (e.f3 == 1 || e.f3 == 5) ? 2 : 4;
            e.load_signed = (e.f3 == 0 || e.f3 == 1);
            if ((e.load_size == 2 && (e.eff_addr & 1)) || (e.load_size == 4 && (e.eff_addr & 3))) e.trap = true;
            return true; }
        case 0x23: {
            if (e.f3 > 2) return false;
            int imm_s = sext(((v >> 25) << 5) | ((v >> 7) & 31), 12);
            e.imm = imm_s; e.is_store = true;
            e.eff_addr = e.a + u32(e.imm);
            int size = e.f3 == 0 ? 1 : e.f3 == 1 ? 2 : 4;
            int off = int(e.eff_addr & 3);
            if ((size == 2 && (e.eff_addr & 1)) || (size == 4 && (e.eff_addr & 3))) e.trap = true;
            e.store_operand = size == 1 ? (e.b & 0xffu) : size == 2 ? (e.b & 0xffffu) : e.b;
            e.store_be = size == 1 ? (1 << off) : size == 2 ? (3 << off) : 15;
            e.store_data_word = size == 1 ? ((e.b & 0xffu) << (8 * off)) :
                                size == 2 ? ((e.b & 0xffffu) << (8 * off)) : e.b;
            return true; }
        case 0x13: {
            e.imm = imm_i; e.writes_rd = true;
            u32 immu = u32(imm_i);
            int sh = int((v >> 20) & 31);
            switch (e.f3) {
            case 0: e.result = e.a + immu; break;
            case 1: if (e.f7 != 0) return false; e.result = e.a << sh; break;
            case 2: e.result = i32(e.a) < imm_i ? 1 : 0; break;
            case 3: e.result = e.a < immu ? 1 : 0; break;
            case 4: e.result = e.a ^ immu; break;
            case 5:
                if (e.f7 == 0) e.result = e.a >> sh;
                else if (e.f7 == 0x20) e.result = u32(i32(e.a) >> sh);
                else return false;
                break;
            case 6: e.result = e.a | immu; break;
            default: e.result = e.a & immu; break;
            }
            return true; }
        case 0x33: {
            e.writes_rd = true;
            if (e.f7 == 1) {
                switch (e.f3) {
                case 0: e.result = e.a * e.b; break;
                case 1: e.result = u32((i64(i32(e.a)) * i64(i32(e.b))) >> 32); break;
                case 2: e.result = u32((i64(i32(e.a)) * i64(e.b)) >> 32); break;
                case 3: e.result = u32((u64(e.a) * u64(e.b)) >> 32); break;
                case 4:
                    e.result = e.b == 0 ? 0xffffffffu : (e.a == 0x80000000u && e.b == 0xffffffffu) ? e.a : u32(i32(e.a) / i32(e.b));
                    break;
                case 5: e.result = e.b == 0 ? 0xffffffffu : e.a / e.b; break;
                case 6:
                    e.result = e.b == 0 ? e.a : (e.a == 0x80000000u && e.b == 0xffffffffu) ? 0 : u32(i32(e.a) % i32(e.b));
                    break;
                default: e.result = e.b == 0 ? e.a : e.a % e.b; break;
                }
                return true;
            }
            int sh = int(e.b & 31);
            switch (e.f3) {
            case 0:
                if (e.f7 == 0) e.result = e.a + e.b;
                else if (e.f7 == 0x20) e.result = e.a - e.b;
                else return false;
                break;
            case 1: if (e.f7) return false; e.result = e.a << sh; break;
            case 2: if (e.f7) return false; e.result = i32(e.a) < i32(e.b) ? 1 : 0; break;
            case 3: if (e.f7) return false; e.result = e.a < e.b ? 1 : 0; break;
            case 4: if (e.f7) return false; e.result = e.a ^ e.b; break;
            case 5:
                if (e.f7 == 0) e.result = e.a >> sh;
                else if (e.f7 == 0x20) e.result = u32(i32(e.a) >> sh);
                else return false;
                break;
            case 6: if (e.f7) return false; e.result = e.a | e.b; break;
            default: if (e.f7) return false; e.result = e.a & e.b; break;
            }
            return true; }
        case 0x0f:
            if (e.f3 == 0) { e.is_fence = true; return true; }
            if (e.f3 == 1) { e.is_fence = true; e.is_fencei = true; return true; }
            return false;
        case 0x73:
            if (v == 0x00100073u) { e.is_ebreak = true; return true; }
            return false;
        default:
            return false;
        }
    }

    int mul_iterations(const Exec& e) const {
        u32 mag;
        if (e.f3 == 0 || e.f3 == 1) {
            i32 s = i32(e.b);
            mag = s < 0 ? u32(-i64(s)) : u32(s);
        } else {
            mag = e.b;
        }
        if (mag == 0) return 1;
        return 32 - __builtin_clz(mag);
    }

    void start_exec(int ci) {
        Core& c = cores[ci];
        if (c.exec.active || c.halted || c.fetch.fifo.empty()) return;
        Exec e;
        e.active = true;
        e.ins = c.fetch.fifo.front();
        c.fetch.fifo.pop_front();
        bool ok = decode_exec(c, e);
        if (!ok) e.trap = true;
        e.stage = 1;
        e.remaining = 1;
        c.exec = e;
        if (c.exec.is_load && !c.exec.trap) issue_load(ci);
    }

    void retire_exec(int ci) {
        Core& c = cores[ci];
        Exec& e = c.exec;
        if (c.retire_count >= kMaxRetire) { timeout = true; done = true; e.active = false; return; }
        if (e.is_store) {
            StoreEntry s;
            s.word_addr = e.eff_addr & ~3u;
            s.path = path_of(e.eff_addr, &s.p);
            s.be = e.store_be;
            s.data = e.store_data_word;
            c.store_fifo.push_back(s);
        }
        u32 load_value = 0;
        if (e.is_load) {
            int off = int(e.eff_addr & 3);
            u32 w = e.loaded_word;
            if (e.load_size == 1) {
                u32 x = (w >> (8 * off)) & 0xffu;
                load_value = e.load_signed ? u32(sext(x, 8)) : x;
            } else if (e.load_size == 2) {
                u32 x = (w >> (8 * off)) & 0xffffu;
                load_value = e.load_signed ? u32(sext(x, 16)) : x;
            } else {
                load_value = w;
            }
            e.result = load_value;
        }
        if (e.writes_rd && e.rd != 0) c.regs[e.rd] = e.result;
        c.regs[0] = 0;
        crc_feed(c, e.ins.pc);
        crc_feed(c, e.successor);
        crc_feed(c, e.ins.expanded);
        if (e.is_load) { crc_feed(c, e.eff_addr); crc_feed(c, load_value); }
        if (e.is_store) { crc_feed(c, e.eff_addr); crc_feed(c, e.store_operand); }
        if (e.is_branch) {
            Predictor& p = c.pred[(e.ins.pc >> 1) & 15u];
            p.valid = true; p.tag = e.ins.pc; p.target = e.branch_target; p.taken = e.taken;
        }
        ++c.retire_count;
        if (c.retire_count % 256 == 0) {
            Record r{ci, c.ckpt_index++, u32(now - c.last_ckpt_time), c.crc_state ^ 0xffffffffu};
            records.push_back(r);
            c.last_ckpt_time = now;
        }
        bool flush = e.is_fencei || (e.successor != e.ins.predicted);
        e.active = false;
        if (flush) flush_fetch(c, e.successor, e.successor != e.ins.predicted);
    }

    void step_execute(int ci) {
        Core& c = cores[ci];
        Exec& e = c.exec;
        if (e.active) {
            if (e.stage == 1) {
                if (--e.remaining == 0) {
                    if (e.trap || e.is_ebreak) {
                        e.stage = 5; e.remaining = 1;
                    } else if (e.is_load) {
                        e.stage = 3;
                    } else {
                        int occ = 2;
                        if (e.opcode == 0x33 && e.f7 == 1) {
                            occ = (e.f3 <= 3) ? 2 + mul_iterations(e) : 34;
                        }
                        e.stage = 2; e.remaining = occ - 1;
                    }
                }
            } else if (e.stage == 2) {
                if (--e.remaining == 0) {
                    if (e.is_store && int(c.store_fifo.size()) >= 4) {
                        e.stage = 4;
                    } else if (e.is_fence && !c.store_fifo.empty()) {
                        e.stage = 4;
                    } else {
                        retire_exec(ci);
                    }
                }
            } else if (e.stage == 3) {
                if (c.load.response) {
                    e.loaded_word = c.load.word;
                    c.load = LoadState{};
                    retire_exec(ci);
                }
            } else if (e.stage == 4) {
                if (e.is_store) {
                    if (int(c.store_fifo.size()) < 4) retire_exec(ci);
                } else if (c.store_fifo.empty()) {
                    retire_exec(ci);
                }
            } else if (e.stage == 5) {
                if (--e.remaining == 0) {
                    e.active = false;
                    if (e.is_ebreak) {
                        c.halted = true;
                        c.fetch.busy = false; c.fetch.fifo.clear();
                    } else {
                        flush_fetch(c, 0);
                    }
                }
            }
        }
        if (!c.exec.active) start_exec(ci);
    }

    void issue_load(int ci);

    int plru_victim(int set) const {
        const auto& b = plru[set];
        if (b[0] == 0) return b[1] == 0 ? 0 : 1;
        return b[2] == 0 ? 2 : 3;
    }
    void plru_access(int set, int way) {
        auto& b = plru[set];
        b[0] = way < 2 ? 1 : 0;
        if (way < 2) b[1] = way == 0 ? 1 : 0;
        else b[2] = way == 2 ? 1 : 0;
    }
    static u32 merge_be(u32 base, u32 over, int be) {
        u32 r = base;
        for (int i = 0; i < 4; ++i) if ((be >> i) & 1) {
            u32 m = 0xffu << (8 * i);
            r = (r & ~m) | (over & m);
        }
        return r;
    }

    void complete_cache_slot_hit(CacheSlot& s, int set, int way) {
        Line& line = cache[set][way];
        int word = int(s.p & 3);
        plru_access(set, way);
        if (s.is_store) {
            line.data[word] = merge_be(line.data[word], s.data, s.be);
            line.dirty = true;
        } else {
            Core& c = cores[s.core];
            c.load.word = merge_be(line.data[word], c.load.saved_data, c.load.saved_be);
            c.load.response = true;
            c.load.inflight = false;
        }
        s.busy = false;
    }
    void process_cache_lookup(CacheSlot& s) {
        int set = int((s.p >> 2) & 7);
        u32 tag = (s.p >> 5) & 0x7ffu;
        for (int w = 0; w < 4; ++w) {
            if (cache[set][w].valid && cache[set][w].tag == tag) {
                complete_cache_slot_hit(s, set, w);
                return;
            }
        }
        s.state = 2; // wait for refill engine
    }

    bool refill_try_setup() {
        int set = refill.set;
        int way = -1;
        for (int w = 0; w < 4; ++w) if (!cache[set][w].valid) { way = w; break; }
        if (way < 0) way = plru_victim(set);
        refill.way = way;
        Line& victim = cache[set][way];
        if (victim.valid && victim.dirty) {
            if (wb.busy) return false;
            wb.busy = true;
            wb.line_p = (victim.tag << 5) | (u32(set) << 2);
            wb.data = victim.data;
            wb.cursor = 0;
        }
        victim.valid = false;
        victim.dirty = false;
        return true;
    }

    void step_refill() {
        if (refill.state == 0) {
            int chosen = -1;
            for (int i = 0; i < 2; ++i) {
                int idx = (miss_turn + i) & 1;
                CacheSlot& s = cache_slots[idx];
                if (s.busy && s.state == 2) { chosen = idx; break; }
            }
            if (chosen >= 0) {
                CacheSlot& s = cache_slots[chosen];
                refill.state = 1; refill.timer = 1;
                refill.slot = chosen; refill.core = s.core;
                refill.set = int((s.p >> 2) & 7);
                refill.tag = (s.p >> 5) & 0x7ffu;
                refill.line_p = s.p & ~3u;
                refill.beats = 0;
                refill.data.fill(0);
                miss_turn = chosen ^ 1;
            }
        } else if (refill.state == 1) {
            if (--refill.timer == 0) { refill.state = 2; refill.timer = 1; }
        } else if (refill.state == 2) {
            if (refill_try_setup()) {
                if (--refill.timer == 0) refill.state = 3;
            }
        } else if (refill.state == 5) {
            if (--refill.timer == 0) {
                Line& line = cache[refill.set][refill.way];
                line.valid = true; line.dirty = false; line.tag = refill.tag;
                line.data = refill.data;
                plru_access(refill.set, refill.way);
                CacheSlot& s = cache_slots[refill.slot];
                if (s.busy) {
                    int word = int(s.p & 3);
                    if (s.is_store) {
                        line.data[word] = merge_be(line.data[word], s.data, s.be);
                        line.dirty = true;
                        s.state = 4; s.timer = 1;
                    } else {
                        Core& c = cores[s.core];
                        c.load.word = merge_be(line.data[word], c.load.saved_data, c.load.saved_be);
                        c.load.response = true;
                        c.load.inflight = false;
                    }
                    if (!s.is_store) s.busy = false;
                }
                // A waiting access to the same line is served from the fill.
                for (auto& other : cache_slots) {
                    if (other.busy && other.state == 2 && (other.p & ~3u) == refill.line_p) {
                        int word = int(other.p & 3);
                        if (other.is_store) {
                            line.data[word] = merge_be(line.data[word], other.data, other.be);
                            line.dirty = true;
                            other.state = 4; other.timer = 1;
                        } else {
                            Core& c = cores[other.core];
                            c.load.word = merge_be(line.data[word], c.load.saved_data, c.load.saved_be);
                            c.load.response = true;
                            c.load.inflight = false;
                            other.busy = false;
                        }
                    }
                }
                refill.state = 0;
                // The next waiting miss was arbitrated during this fill.
                for (int i = 0; i < 2; ++i) {
                    int idx = (miss_turn + i) & 1;
                    CacheSlot& ns = cache_slots[idx];
                    if (ns.busy && ns.state == 2) {
                        refill.state = 2; refill.timer = 1;
                        refill.slot = idx; refill.core = ns.core;
                        refill.set = int((ns.p >> 2) & 7);
                        refill.tag = (ns.p >> 5) & 0x7ffu;
                        refill.line_p = ns.p & ~3u;
                        refill.beats = 0;
                        refill.data.fill(0);
                        miss_turn = idx ^ 1;
                        break;
                    }
                }
            }
        }
    }

    void step_writeback_stream() {
        if (!wb.busy || stage_count >= 4) return;
        if (stage_count == 0) stage_line_p = wb.line_p;
        if (stage_line_p != wb.line_p) return;
        stage_data[stage_count++] = wb.data[wb.cursor++];
        if (wb.cursor >= 4) wb.busy = false;
        if (stage_count == 4) stage_offer = true;
    }

    void accept_cache_slot(int ci, bool is_store, u32 p, int be, u32 data) {
        CacheSlot& s = cache_slots[ci];
        s.busy = true; s.is_store = is_store; s.core = ci; s.p = p;
        s.be = be; s.data = data; s.state = 1; s.timer = 1;
    }

    void build_offers_and_accept() {
        offers = std::array<PortOffer, 3>{};
        for (int ci = 0; ci < 2; ++ci) {
            Core& c = cores[ci];
            bool load_present = c.load.offer;
            bool try_load_first = load_present && !c.store_offer_active;
            bool port_used = false;
            if (try_load_first) {
                port_used = true; // a presented load occupies the data port
                if (c.load.offer_age >= 1) {
                    if (c.load.path == Path::Cached) {
                        if (!cache_slots[ci].busy) {
                            accept_cache_slot(ci, false, c.load.p, 0, 0);
                            c.load.offer = false; c.load.inflight = true;
                        }
                    } else if (c.load.path == Path::Direct) {
                        PortOffer& o = offers[ci];
                        o.present = true; o.kind = 0; o.core = ci;
                        o.txn.port = ci; o.txn.is_write = false; o.txn.p = c.load.p;
                        o.txn.burst = 1; o.txn.core = ci;
                    }
                }
            }
            if (!port_used && !c.store_fifo.empty()) {
                c.store_offer_active = true;
                StoreEntry& st = c.store_fifo.front();
                if (st.path == Path::Unmapped) {
                    c.store_fifo.pop_front();
                    c.store_offer_active = false;
                    port_used = true;
                } else if (st.path == Path::Cached) {
                    if (!cache_slots[ci].busy) {
                        accept_cache_slot(ci, true, st.p, st.be, st.data);
                        c.store_fifo.pop_front();
                        c.store_offer_active = false;
                    }
                    port_used = true;
                } else {
                    PortOffer& o = offers[ci];
                    o.present = true; o.kind = 1; o.core = ci;
                    o.txn.port = ci; o.txn.is_write = true; o.txn.p = st.p;
                    o.txn.burst = 1; o.txn.core = ci;
                    o.txn.wdata[0] = st.data; o.txn.wbe[0] = st.be;
                    port_used = true;
                }
            }
            if (!port_used && load_present && !try_load_first) {
                // No store to offer (store_offer_active can only be set with a
                // FIFO entry, handled above); present the load.
                if (c.load.offer_age >= 1) {
                    if (c.load.path == Path::Cached) {
                        if (!cache_slots[ci].busy) {
                            accept_cache_slot(ci, false, c.load.p, 0, 0);
                            c.load.offer = false; c.load.inflight = true;
                        }
                    } else if (c.load.path == Path::Direct) {
                        PortOffer& o = offers[ci];
                        o.present = true; o.kind = 0; o.core = ci;
                        o.txn.port = ci; o.txn.is_write = false; o.txn.p = c.load.p;
                        o.txn.burst = 1; o.txn.core = ci;
                    }
                }
            }
        }
        PortOffer& o = offers[2];
        if (stage_offer) {
            o.present = true; o.kind = 3;
            o.txn.port = 2; o.txn.is_write = true; o.txn.p = stage_line_p;
            o.txn.burst = 4; o.txn.wdata = stage_data;
            o.txn.wbe = {{15, 15, 15, 15}};
        } else if (refill.state == 3) {
            o.present = true; o.kind = 2;
            o.txn.port = 2; o.txn.is_write = false; o.txn.p = refill.line_p;
            o.txn.burst = 4; o.txn.for_refill = true;
        }
    }

    void controller_admit() {
        bool any = false;
        int last_admitted = -1;
        for (int i = 0; i < 3; ++i) {
            int port = (admit_ptr + i) % 3;
            PortOffer& o = offers[port];
            if (!o.present || int(ctrl_queue.size()) >= 8) continue;
            o.txn.id = next_txn_id++;
            o.txn.seq = next_seq++;
            o.txn.age = 0; o.txn.beats_issued = 0; o.txn.admit_time = now;
            ctrl_queue.push_back(o.txn);
            any = true; last_admitted = port;
            if (o.kind == 0) {
                cores[o.core].load.offer = false;
                cores[o.core].load.inflight = true;
            } else if (o.kind == 1) {
                cores[o.core].store_fifo.pop_front();
                cores[o.core].store_offer_active = false;
            } else if (o.kind == 2) {
                refill.state = 4; refill.txn_id = o.txn.id;
            } else {
                stage_offer = false; stage_count = 0;
            }
            o.present = false;
        }
        if (any) {
            admit_ptr = (last_admitted + 1) % 3;
            if (power_down) { power_down = false; wake_until = now + 6; pd_idle = 0; }
        }
    }

    int txn_next_cmd(const Txn& t, u64* ready_out) const {
        int bank = bank_of(t.p);
        int row = row_of(t.p);
        const Bank& b = banks[bank];
        if (t.beats_issued > 0) {
            u64 r = b.next_col;
            for (int g = 0; g < 2; ++g) if (have_col_group[g]) r = std::max(r, last_col_group[g] + u64(g == group_of(bank) ? kTCCD_L : kTCCD_S));
            r = std::max(r, t.is_write ? std::max(rd_wr_same[group_of(bank)], rd_wr_cross[group_of(bank)]) : std::max(wr_rd_same[group_of(bank)], wr_rd_cross[group_of(bank)]));
            *ready_out = r;
            return 2;
        }
        if (!b.open) {
            u64 r = b.next_act;
            if (t.for_refill && have_ref_bank[bank]) r = std::max(r, last_ref_bank[bank] + u64(kTRFC + 1));
            int gact = group_of(bank);
            for (int g = 0; g < 2; ++g) if (have_act_group[g]) r = std::max(r, last_act_group[g] + u64(g == gact ? kTRRD_L : kTRRD_S));
            if (int(act_history.size()) >= 4) r = std::max(r, act_history.front() + u64(kTFAW));
            *ready_out = r;
            return 0;
        }
        if (b.row != row) {
            *ready_out = b.next_pre;
            return 1;
        }
        u64 r = b.next_col;
        for (int g = 0; g < 2; ++g) if (have_col_group[g]) r = std::max(r, last_col_group[g] + u64(g == group_of(bank) ? kTCCD_L : kTCCD_S));
        r = std::max(r, t.is_write ? std::max(rd_wr_same[group_of(bank)], rd_wr_cross[group_of(bank)]) : std::max(wr_rd_same[group_of(bank)], wr_rd_cross[group_of(bank)]));
        *ready_out = r;
        return 2;
    }

    bool txn_dependency_blocked(const Txn& t) const {
        for (const auto& o : ctrl_queue) {
            if (o.seq >= t.seq) break;
            if ((o.p >> 2) == (t.p >> 2) && (o.is_write || t.is_write)) return true;
        }
        return false;
    }

    void issue_command(std::deque<Txn>::iterator it, int cmd) {
        Txn& t = *it;
        int bank = bank_of(t.p);
        int row = row_of(t.p);
        Bank& b = banks[bank];
        bus_used = true;
        if (cmd == 0) { // ACT
            b.open = true; b.row = row;
            b.next_col = now + u64(kTRCD);
            b.next_pre = now + u64(kTRAS);
            b.next_act = now + u64(kTRC);
            b.idle_timer = 0;
            int g = group_of(bank);
            last_act_group[g] = now; have_act_group[g] = true;
            act_history.push_back(now);
            while (int(act_history.size()) > 4) act_history.pop_front();
            feed_hot(bank, row);
            return;
        }
        if (cmd == 1) { // PRE
            b.open = false;
            b.next_act = std::max(b.next_act, now + u64(kTRP));
            b.idle_timer = 0;
            return;
        }
        int beat = t.beats_issued;
        u32 wp = t.p + u32(beat);
        DataEvent ev;
        ev.txn_id = t.id; ev.beat = beat; ev.is_write = t.is_write; ev.p = wp;
        ev.core = t.core; ev.for_refill = t.for_refill;
        if (t.is_write) {
            ev.time = now + u64(kCWL); ev.value = t.wdata[beat]; ev.be = t.wbe[beat];
            { int g = group_of(bank); wr_rd_same[g] = std::max(wr_rd_same[g], now + u64(kTWTR)); wr_rd_cross[1-g] = std::max(wr_rd_cross[1-g], now + u64(kTWTR_S)); }
            b.next_pre = std::max(b.next_pre, now + u64(kCWL + kTWR));
        } else {
            ev.time = now + u64(kCL); ev.value = dram[wp];
            { int g = group_of(bank); rd_wr_same[g] = std::max(rd_wr_same[g], now + u64(kTRTW)); rd_wr_cross[1-g] = std::max(rd_wr_cross[1-g], now + u64(kTRTW_S)); }
            b.next_pre = std::max(b.next_pre, now + u64(kTRTP));
        }
        data_events.push_back(ev);
        int g = group_of(bank);
        last_col_group[g] = now; have_col_group[g] = true;
        b.next_col = now + u64(kTCCD_L);
        b.idle_timer = kAutoPre + 1;
        ++t.beats_issued;
        if (t.burst > 1 && t.beats_issued < t.burst) burst_owner = i64(t.id);
        if (t.beats_issued >= t.burst) {
            if (burst_owner == i64(t.id)) burst_owner = -1;
            if (!t.is_write) ctrl_queue.erase(it);
        }
    }

    void step_refresh_timer() {
        if (ref_grace_until != 0 && now >= ref_grace_until) { ref_grace_until = 0; if (ref_remaining > 0) ref_forced = true; }
        if (now >= next_ref_event) {
            ref_remaining = std::min(28, ref_remaining + 4);
            if (ref_remaining >= 16 && !ref_forced && ref_grace_until == 0) ref_forced = true;
            next_ref_event += kRefPeriod;
            ref_pause_applied = false;
        }
    }
    bool try_issue_refresh() {
        if (ref_remaining <= 0) { ref_forced = false; ref_grace_until = 0; return false; }
        if (!ref_forced) {
            for (const auto& t : ctrl_queue) {
                if (t.burst <= 1 || t.beats_issued != 0) continue;
                u64 ready = 0;
                if (txn_next_cmd(t, &ready) == 2 && now >= ready && !txn_dependency_blocked(t)) return false;
            }
        }
        if (ref_forced) {
            bool all_ready = true;
            for (int bank = 0; bank < 4; ++bank) if (banks[bank].open || now < banks[bank].next_act) all_ready = false;
            if (all_ready) {
                { u64 dur = ref_remaining <= 4 ? 27 : 24;
                for (int bank = 0; bank < 4; ++bank) {
                    banks[bank].next_act = now + dur;
                    banks[bank].next_col = std::max(banks[bank].next_col, now + dur);
                    banks[bank].next_pre = std::max(banks[bank].next_pre, now + dur);
                    last_ref_bank[bank] = now; have_ref_bank[bank] = true;
                } }
                last_ref_group[0] = last_ref_group[1] = now; have_ref_group[0] = have_ref_group[1] = true;
                ref_remaining = ref_remaining >= 4 ? ref_remaining - 4 : 0;
                ref_drain_until = now + 24;
                bus_used = true;
                ref_pause_applied = true;
                return true;
            }
            for (int bank = 0; bank < 4; ++bank) {
                Bank& b = banks[bank];
                if (!b.open || now < b.next_pre) continue;
                b.open = false;
                b.next_act = std::max(b.next_act, now + u64(kTRP));
                b.idle_timer = 0;
                bus_used = true;
                return true;
            }
            return false;
        }
        for (int k = 0; k < 4; ++k) {
            int bank = (ref_cursor + k) & 3;
            Bank& b = banks[bank];
            if (b.open || now < b.next_act) continue;
            for (const auto& t : ctrl_queue) {
                if (t.beats_issued <= 0 || t.beats_issued >= t.burst) continue;
                u64 ready = 0;
                if (txn_next_cmd(t, &ready) == 2 && now >= ready) banks[bank_of(t.p)].next_col = std::max(banks[bank_of(t.p)].next_col, now + 2);
            }
            --ref_remaining;
            { int g = group_of(bank); last_ref_group[g] = now; have_ref_group[g] = true; last_ref_bank[bank] = now; have_ref_bank[bank] = true; }
            ref_drain_until = now + u64(kTRFC);
            b.open = false;
            b.next_act = now + u64(kTRFC);
            b.next_col = std::max(b.next_col, now + u64(kTRFC));
            b.next_pre = std::max(b.next_pre, now + u64(kTRFC));
            b.idle_timer = 0;
            ref_cursor = (bank + 1) & 3;
            bus_used = true;
ref_pause_applied = true;

            return true;
        }
        return false;
    }

    void feed_hot(int bank, int row) {
        auto& tab = hot[bank];
        for (auto& h : tab) {
            if (h.valid && h.row == row) {
                if (h.count < 127) ++h.count;
                if (h.count >= kHotThresh) {
                    h.count -= kHotDec;
                    if (int(victim_queue.size()) < 4) victim_queue.push_back(Victim{bank, (row + 510) & 511});
                    if (int(victim_queue.size()) < 4) victim_queue.push_back(Victim{bank, (row + 2) & 511});
                }
                return;
            }
        }
        for (auto& h : tab) {
            if (!h.valid) { h.valid = true; h.row = row; h.count = 1; return; }
        }
        for (auto& h : tab) if (h.count > 0) --h.count;
    }
    bool try_issue_mitigation() {
        for (auto it = victim_queue.begin(); it != victim_queue.end(); ++it) {
            Bank& b = banks[it->bank];
            if (b.open || now < b.next_act) continue;
            for (const auto& t : ctrl_queue) {
                if (t.beats_issued >= t.burst || bank_of(t.p) == it->bank) continue;
                u64 ready = 0;
                int cmd = txn_next_cmd(t, &ready);
                if (cmd == 2 && now >= ready && !txn_dependency_blocked(t)) return false;
            }
            b.next_act = now + u64(kVictimDur);
            b.next_col = std::max(b.next_col, now + u64(kVictimDur));
            b.next_pre = std::max(b.next_pre, now + u64(kVictimDur));
            bus_used = true;
            victim_queue.erase(it);
            return true;
        }
        return false;
    }

    void step_dram_scheduler() {
        if (power_down || now < wake_until) { for (auto& t : ctrl_queue) if (t.age < 127) ++t.age; return; }
        for (auto& t : ctrl_queue) if (t.age < 127) ++t.age;
        if (try_issue_refresh()) return;
        if (ref_forced) return;
        if (try_issue_mitigation()) return;
        int writes = 0;
        for (auto& t : ctrl_queue) if (t.is_write) ++writes;
        if (write_draining) { if (writes <= kWriteLow) write_draining = false; }
        else if (writes >= kWriteHigh) write_draining = true;

        struct Cand { std::deque<Txn>::iterator it; int cmd; };
        std::vector<Cand> cands;
        bool have_owner = false;
        for (auto it = ctrl_queue.begin(); it != ctrl_queue.end(); ++it) {
            if (it->beats_issued >= it->burst) continue;
            if (burst_owner >= 0 && i64(it->id) == burst_owner) have_owner = true;
            u64 ready = 0;
            int cmd = txn_next_cmd(*it, &ready);
            if (ref_forced && cmd == 0) continue;
            if (now < ready) continue;
            if (txn_dependency_blocked(*it)) continue;
            { bool vic=false; for (auto& vv : victim_queue) if (vv.bank==bank_of(it->p)) vic=true; bool osb=false; for (auto jt=ctrl_queue.begin(); jt!=it; ++jt) if (bank_of(jt->p)==bank_of(it->p) && ((it->is_write && (vic || it->burst > 1)) || jt->age >= 32)) osb=true; if (osb && it->beats_issued == 0) continue; }

            cands.push_back({it, cmd});
        }
        if (cands.empty()) return;
        // Burst owner first for its column beats.
        if (have_owner) {
            for (auto& cd : cands) {
                if (i64(cd.it->id) == burst_owner && cd.cmd == 2) { issue_command(cd.it, cd.cmd); return; }
            }
            // While waiting between beats, disallow other column commands.
            std::vector<Cand> filtered;
            for (auto& cd : cands) if (cd.cmd != 2) filtered.push_back(cd);
            if (filtered.empty()) return;
            cands = filtered;
        }
        // Starvation avoidance.
        Cand* chosen = nullptr;
        for (auto& cd : cands) {
            if (cd.it->age >= kAgeThresh && (!chosen || cd.it->seq < chosen->it->seq)) chosen = &cd;
        }
        if (!chosen) {
            bool want_write = write_draining;
            std::vector<Cand*> pref;
            for (auto& cd : cands) if (cd.it->is_write == want_write) pref.push_back(&cd);
            if (pref.empty()) for (auto& cd : cands) pref.push_back(&cd);
            std::sort(pref.begin(), pref.end(), [](Cand* x, Cand* y) {
                int cx = x->cmd == 2 ? 0 : x->cmd == 0 ? 1 : 2;
                int cy = y->cmd == 2 ? 0 : y->cmd == 0 ? 1 : 2;
                if (cx != cy) return cx < cy;
                return x->it->seq < y->it->seq;
            });
            chosen = pref.front();
        }
        issue_command(chosen->it, chosen->cmd);
    }

    void step_auto_precharge() {
        for (int i = 0; i < 4; ++i) {
            Bank& b = banks[i];
            if (!b.open || b.idle_timer <= 0) continue;
            if (--b.idle_timer != 0) continue;
            bool pending = false;
            for (auto& t : ctrl_queue) if (bank_of(t.p) == i) pending = true;
            if (pending) { b.idle_timer = 0; continue; }
            if (!bus_used && now >= b.next_pre) {
                b.open = false;
                b.next_act = std::max(b.next_act, now + u64(kTRP));
                bus_used = true;
            } else {
                b.idle_timer = 1;
            }
        }
    }

    void step_power_down() {
        if (power_down) return;
        bool all_closed = true;
        for (const auto& b : banks) if (b.open || now + 1 < b.next_act) all_closed = false;
        bool pending = !ctrl_queue.empty() || !data_events.empty();
        for (const auto& o : offers) if (o.present) pending = true;
        if (refill.state >= 3 || stage_offer) pending = true;
        if (all_closed && !pending) {
            if (++pd_idle >= 12) power_down = true;
        } else pd_idle = 0;
    }

    void step_memory() {
        bus_used = false;
        step_refresh_timer();
        // Data pipeline deliveries.
        std::vector<DataEvent> keep;
        keep.reserve(data_events.size());
        for (auto& ev : data_events) {
            if (ev.time > now) { keep.push_back(ev); continue; }
            if (ev.is_write) {
                dram[ev.p] = merge_be(dram[ev.p], ev.value, ev.be);
                for (auto it = ctrl_queue.begin(); it != ctrl_queue.end(); ++it) {
                    if (it->id == ev.txn_id && it->beats_issued >= it->burst && ev.beat == it->burst - 1) { ctrl_queue.erase(it); break; }
                }
            } else if (ev.for_refill) {
                if (refill.state == 4 && refill.txn_id == ev.txn_id) {
                    refill.data[ev.beat] = ev.value;
                    if (++refill.beats >= 4) { refill.state = 5; refill.timer = 2; }
                }
            } else if (ev.core >= 0) {
                Core& c = cores[ev.core];
                c.load.word = merge_be(ev.value, c.load.saved_data, c.load.saved_be);
                c.load.response = true;
                c.load.inflight = false;
            }
        }
        data_events.swap(keep);
        // Activate load offers one tick after issue.
        for (auto& c : cores) {
            if (c.load.offer_timer > 0 && --c.load.offer_timer == 0) { c.load.offer = true; c.load.offer_age = 0; }
        }
        // Local load responses.
        for (auto& c : cores) {
            if (c.load.local_timer > 0 && --c.load.local_timer == 0) {
                c.load.response = true;
                c.load.inflight = false;
            }
        }
        // Cache lookup completions.
        for (auto& s : cache_slots) {
            if (s.busy && s.state == 4 && --s.timer == 0) s.busy = false;
            else if (s.busy && (s.state == 1 || s.state == 3) && --s.timer == 0) process_cache_lookup(s);
        }
        step_refill();
        step_writeback_stream();
        build_offers_and_accept();
        controller_admit();
        for (auto& c : cores) if (c.load.offer) ++c.load.offer_age;
        step_dram_scheduler();
        step_auto_precharge();
        step_power_down();
    }

    bool all_drained() const {
        for (const auto& c : cores) {
            if (!c.store_fifo.empty() || c.load.offer || c.load.inflight) return false;
        }
        for (const auto& s : cache_slots) if (s.busy) return false;
        if (refill.state != 0 || wb.busy || stage_count != 0 || stage_offer) return false;
        if (!ctrl_queue.empty() || !data_events.empty()) return false;
        return true;
    }

    void run() {
        reset_run_state();
        ran = true;
        while (!done) {
            ++now;
            if (now > kLimit) { timeout = true; done = true; break; }
            step_memory();
            step_fetch(0);
            step_fetch(1);
            step_execute(0);
            if (done) break;
            step_execute(1);
            step_fetch_start(0);
            step_fetch_start(1);
            if (done) break;
            if (cores[0].halted && cores[1].halted && all_drained()) done = true;
        }
        std::stable_sort(records.begin(), records.end(), [](const Record& x, const Record& y) {
            // Records were appended in tick order with core 0 processed first;
            // stable sort is unnecessary but harmless as a no-op safeguard.
            (void)x; (void)y; return false;
        });
    }
};

void DeviceVP::Impl::issue_load(int ci) {
    Core& c = cores[ci];
    Exec& e = c.exec;
    LoadState& l = c.load;
    l = LoadState{};
    l.word_addr = e.eff_addr & ~3u;
    l.path = path_of(e.eff_addr, &l.p);
    int be = 0;
    u32 data = 0;
    for (auto it = c.store_fifo.rbegin(); it != c.store_fifo.rend(); ++it) {
        if (it->word_addr != l.word_addr) continue;
        for (int i = 0; i < 4; ++i) {
            if (((it->be >> i) & 1) && !((be >> i) & 1)) {
                be |= 1 << i;
                u32 m = 0xffu << (8 * i);
                data = (data & ~m) | (it->data & m);
            }
        }
    }
    l.saved_be = be;
    l.saved_data = data;
    if (be == 15) {
        l.word = data; l.inflight = true; l.local_timer = 2;
    } else if (l.path == Path::Unmapped) {
        l.word = data; l.inflight = true; l.local_timer = 3;
    } else {
        l.offer_timer = 1;
    }
}

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name), impl_(new Impl) {
    target.register_b_transport(this, &DeviceVP::transport);
}
DeviceVP::~DeviceVP() = default;

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    Impl& s = *impl_;
    u64 addr = tx.get_address();
    unsigned char* ptr = tx.get_data_ptr();
    unsigned len = tx.get_data_length();
    if (ptr == nullptr || len != 4) {
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return;
    }
    u32 val = 0;
    for (int i = 0; i < 4; ++i) val |= u32(ptr[i]) << (8 * i);
    bool is_write = tx.get_command() == tlm::TLM_WRITE_COMMAND;
    constexpr u64 kCtrl = 0x40000000ull;
    u32 out = 0;
    if (is_write) {
        if (addr < 0x4000ull) {
            s.imem[0][(addr >> 2) & 4095] = val;
        } else if (addr >= 0x4000ull && addr < 0x8000ull) {
            s.imem[1][((addr - 0x4000ull) >> 2) & 4095] = val;
        } else if (addr >= 0x10000000ull && addr < 0x10040000ull) {
            s.dram[(addr >> 2) & 0xffffu] = val;
        } else if (addr >= 0x20000000ull && addr < 0x20040000ull) {
            s.dram[0x10000u | ((addr >> 2) & 0xffffu)] = val;
        } else if (addr == kCtrl) {
            if (val & 2u) s.reset_all();
            if (val & 1u) s.run();
        }
    } else {
        if (addr == kCtrl + 4) {
            out = kLimit;
        } else if (addr == kCtrl + 8) {
            out = (s.done ? 1u : 0u) | (s.timeout ? 2u : 0u) | (u32(s.records.size()) << 8);
        } else if (addr >= kCtrl + 0x100ull && addr < kCtrl + 0x100ull + 64ull * 16ull) {
            u64 off = addr - (kCtrl + 0x100ull);
            size_t idx = size_t(off / 16);
            int word = int((off % 16) / 4);
            if (idx < s.records.size()) {
                const Impl::Record& r = s.records[idx];
                out = word == 0 ? (u32(r.idx << 1) | u32(r.core)) : word == 1 ? r.delta : word == 2 ? r.crc : 0u;
            }
        } else if (addr < 0x4000ull) {
            out = s.imem[0][(addr >> 2) & 4095];
        } else if (addr >= 0x4000ull && addr < 0x8000ull) {
            out = s.imem[1][((addr - 0x4000ull) >> 2) & 4095];
        } else if (addr >= 0x10000000ull && addr < 0x10040000ull) {
            out = s.dram[(addr >> 2) & 0xffffu];
        } else if (addr >= 0x20000000ull && addr < 0x20040000ull) {
            out = s.dram[0x10000u | ((addr >> 2) & 0xffffu)];
        }
        for (int i = 0; i < 4; ++i) ptr[i] = (out >> (8 * i)) & 0xffu;
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
