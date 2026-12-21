#include "device_vp.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <utility>
#include <vector>

namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;
using i64 = std::int64_t;

constexpr int CLK_LIMIT = 200000;
constexpr int RET_LIMIT = 8192;
// DRAM timing parameters (cycles)
constexpr int T_RCD = 6;
constexpr int T_RCD_WR = 7;
constexpr int T_RP = 6;
constexpr int T_RAS = 10;
constexpr int T_RC = 16;
constexpr int T_RTP = 4;
constexpr int T_WR_TO_PRE = 10; // from WR column
constexpr int T_CCD_L = 4;
constexpr int T_CCD_S = 2;
constexpr int T_RTW = 8;
constexpr int T_WTR = 8;
constexpr int T_RRD_L = 4;
constexpr int T_RRD_S = 3;
constexpr int T_FAW = 20;
constexpr int READ_LAT = 6;   // RD column to data/route
constexpr int WRITE_LAT = 5;  // WR column to array commit
constexpr int AUTO_PRE_IDLE = 13;
constexpr int PD_ENTRY = 16;
constexpr int WAKE_ACT = 7; // admission to earliest ACT in wake (normal 1)
constexpr int WRITE_HIGH = 6;
constexpr int WRITE_LOW = 0;
constexpr int REF_DEFER_DUR = 22;
constexpr int MIT_DUR = 20;
constexpr int HOT_THRESH = 8;
constexpr int HOT_SUB = 4;
constexpr int AGE_BYPASS = 48;
constexpr int AGE_BYPASS_WR = 20;
constexpr int MAX_BYPASS = 1;
constexpr int PRE_IDLE = 8;

u32 sext(u32 v, int bits) {
    u32 m = 1u << (bits - 1);
    return (v ^ m) - m;
}
int bitlen(u32 v) { int n = 0; while (v) { ++n; v >>= 1; } return n; }

void crc_feed_word(u32 &crc, u32 w) {
    for (int i = 0; i < 4; ++i) {
        crc ^= (w >> (8 * i)) & 0xffu;
        for (int k = 0; k < 8; ++k) {
            bool bit = crc & 1u;
            crc >>= 1;
            if (bit) crc ^= 0xedb88320u;
        }
    }
}

// Encoders for expanded compact instructions
u32 enc_addi(int rd, int rs1, int imm) { return (u32(imm & 0xfff) << 20) | (u32(rs1) << 15) | (u32(rd) << 7) | 0x13u; }
u32 enc_add(int rd, int rs1, int rs2) { return (u32(rs2) << 20) | (u32(rs1) << 15) | (u32(rd) << 7) | 0x33u; }
u32 enc_lw(int rd, int rs1, int imm) { return (u32(imm & 0xfff) << 20) | (u32(rs1) << 15) | (2u << 12) | (u32(rd) << 7) | 0x03u; }
u32 enc_sw(int rs2, int rs1, int imm) { return (u32((imm >> 5) & 0x7f) << 25) | (u32(rs2) << 20) | (u32(rs1) << 15) | (2u << 12) | (u32(imm & 31) << 7) | 0x23u; }
u32 enc_jal(int rd, int off) {
    u32 d = u32(off);
    return ((d & 0x100000u) << 11) | ((d & 0x7feu) << 20) | ((d & 0x800u) << 9) | (d & 0xff000u) | (u32(rd) << 7) | 0x6fu;
}
u32 enc_branch(int f3, int rs1, int rs2, int off) {
    u32 d = u32(off);
    return ((d & 0x1000u) << 19) | ((d & 0x7e0u) << 20) | (u32(rs2) << 20) | (u32(rs1) << 15) | (u32(f3) << 12) | ((d & 0x1eu) << 7) | ((d & 0x800u) >> 4) | 0x63u;
}

enum class Kind { ALU, LOAD, STORE, BRANCH, JAL, JALR, FENCE, FENCEI, EBREAK, ILLEGAL };

struct Exec {
    Kind kind = Kind::ILLEGAL;
    u32 pc = 0;
    u32 next_pc = 0;
    u32 fall_pc = 0;
    u32 encoding = 0; // expanded
    int len = 4;
    bool cross = false;
    int rd = 0;
    bool wr = false;
    u32 result = 0;
    int iter_extra = 0;
    // branch
    bool conditional = false;
    bool taken = false;
    u32 branch_target = 0;
    // memory
    u32 addr = 0;
    int size = 0;
    bool load_signed = false;
    u32 store_right = 0; // right justified operand
    u32 store_word = 0;  // aligned data
    u32 store_mask = 0;  // byte mask 0..15
    bool trap = false;
};

struct Sim {
    std::array<std::array<u32,4096>,2> &imem;
    std::array<u32,131072> &dmem;
    std::vector<DeviceVP::Record> &records;
    bool &timeout_flag;
    Sim(std::array<std::array<u32,4096>,2>& i, std::array<u32,131072>& d,
        std::vector<DeviceVP::Record>& r, bool& t): imem(i), dmem(d), records(r), timeout_flag(t) {}

    // ---------- instruction fetch/decode ----------
    u32 half(int core, u32 pc) const {
        u32 w = imem[core][(pc >> 2) & 0xfffu];
        return (pc & 2u) ? (w >> 16) : (w & 0xffffu);
    }
    Exec decode(int core, u32 pc, const std::array<u32,32>& regs) {
        Exec e; e.pc = pc;
        u32 h = half(core, pc);
        u32 raw;
        if ((h & 3u) != 3u) {
            e.len = 2; e.fall_pc = pc + 2;
            if (!expand_compact(h, e, regs)) { e.kind = Kind::ILLEGAL; e.trap = true; e.encoding = h; return e; }
            raw = e.encoding;
        } else {
            e.len = 4; e.fall_pc = pc + 4; e.cross = (pc & 2u) != 0;
            raw = h | (half(core, pc + 2) << 16);
            e.encoding = raw;
        }
        e.next_pc = e.fall_pc;
        decode32(raw, e, regs);
        return e;
    }
    bool expand_compact(u32 h, Exec& e, const std::array<u32,32>&) {
        if (h == 0) return false;
        u32 q = h & 3u, f3 = (h >> 13) & 7u;
        int imm6 = i32(sext((((h >> 12) & 1u) << 5) | ((h >> 2) & 31u), 6));
        if (q == 0) {
            int rs1 = 8 + int((h >> 7) & 7u);
            int r2 = 8 + int((h >> 2) & 7u);
            int off = int(((h >> 10) & 7u) << 3) | int(((h >> 6) & 1u) << 2) | int(((h >> 5) & 1u) << 6);
            if (f3 == 2) { e.encoding = enc_lw(r2, rs1, off); return true; }
            if (f3 == 6) { e.encoding = enc_sw(r2, rs1, off); return true; }
            return false;
        }
        if (q == 1) {
            int rd = int((h >> 7) & 31u);
            if (f3 == 0) { // c.addi / c.nop
                if (rd == 0 || imm6 == 0) e.encoding = enc_addi(0,0,0);
                else e.encoding = enc_addi(rd, rd, imm6);
                return true;
            }
            if (f3 == 2) { // c.li
                if (rd == 0) e.encoding = enc_addi(0,0,0);
                else e.encoding = enc_addi(rd, 0, imm6);
                return true;
            }
            if (f3 == 5) { // c.j
                u32 v = (((h>>12)&1u)<<11) | (((h>>11)&1u)<<4) | (((h>>9)&3u)<<8) | (((h>>8)&1u)<<10) |
                        (((h>>7)&1u)<<6) | (((h>>6)&1u)<<7) | (((h>>3)&7u)<<1) | (((h>>2)&1u)<<5);
                int off = i32(sext(v, 12));
                e.encoding = enc_jal(0, off); return true;
            }
            if (f3 == 6 || f3 == 7) {
                int rs1 = 8 + int((h >> 7) & 7u);
                u32 v = (((h>>12)&1u)<<8) | (((h>>10)&3u)<<3) | (((h>>5)&3u)<<6) | (((h>>3)&3u)<<1) | (((h>>2)&1u)<<5);
                int off = i32(sext(v, 9));
                e.encoding = enc_branch(f3 == 6 ? 0 : 1, rs1, 0, off); return true;
            }
            return false;
        }
        if (q == 2 && f3 == 4) {
            int rd = int((h >> 7) & 31u);
            int rs2 = int((h >> 2) & 31u);
            if (rs2 == 0) return false;
            bool is_add = (h >> 12) & 1u;
            if (rd == 0) e.encoding = enc_addi(0,0,0);
            else e.encoding = enc_add(rd, is_add ? rd : 0, rs2);
            return true;
        }
        return false;
    }
    void decode32(u32 raw, Exec& e, const std::array<u32,32>& regs) {
        u32 op = raw & 0x7fu;
        int rd = int((raw >> 7) & 31u), f3 = int((raw >> 12) & 7u), rs1 = int((raw >> 15) & 31u), rs2 = int((raw >> 20) & 31u);
        int f7 = int((raw >> 25) & 0x7fu);
        u32 a = regs[rs1], b = regs[rs2];
        i32 imm_i = i32(sext(raw >> 20, 12));
        auto setrd = [&](u32 v){ e.kind = Kind::ALU; e.rd = rd; e.wr = true; e.result = v; };
        switch (op) {
        case 0x37: setrd(raw & 0xfffff000u); return;
        case 0x17: setrd(e.pc + (raw & 0xfffff000u)); return;
        case 0x6f: {
            u32 v = (((raw>>31)&1u)<<20) | (((raw>>12)&0xffu)<<12) | (((raw>>20)&1u)<<11) | (((raw>>21)&0x3ffu)<<1);
            i32 off = i32(sext(v, 21));
            e.kind = Kind::JAL; e.rd = rd; e.wr = true; e.result = e.fall_pc; e.next_pc = e.pc + u32(off); e.taken = true; return;
        }
        case 0x67:
            if (f3 != 0) break;
            e.kind = Kind::JALR; e.rd = rd; e.wr = true; e.result = e.fall_pc; e.next_pc = (a + u32(imm_i)) & ~1u; e.taken = true; return;
        case 0x63: {
            if (f3 == 2 || f3 == 3) break;
            u32 v = (((raw>>31)&1u)<<12) | (((raw>>7)&1u)<<11) | (((raw>>25)&0x3fu)<<5) | (((raw>>8)&0xfu)<<1);
            i32 off = i32(sext(v, 13));
            bool tk = false;
            switch (f3) {
                case 0: tk = a == b; break; case 1: tk = a != b; break;
                case 4: tk = i32(a) < i32(b); break; case 5: tk = i32(a) >= i32(b); break;
                case 6: tk = a < b; break; case 7: tk = a >= b; break;
            }
            e.kind = Kind::BRANCH; e.conditional = true; e.taken = tk; e.branch_target = e.pc + u32(off);
            e.next_pc = tk ? e.branch_target : e.fall_pc; return;
        }
        case 0x03: {
            int sz = (f3 == 0 || f3 == 4) ? 1 : (f3 == 1 || f3 == 5) ? 2 : (f3 == 2) ? 4 : 0;
            if (!sz) break;
            e.kind = Kind::LOAD; e.rd = rd; e.wr = true; e.size = sz; e.load_signed = (f3 < 4);
            e.addr = a + u32(imm_i);
            if ((sz == 2 && (e.addr & 1u)) || (sz == 4 && (e.addr & 3u))) e.trap = true;
            return;
        }
        case 0x23: {
            int sz = (f3 == 0) ? 1 : (f3 == 1) ? 2 : (f3 == 2) ? 4 : 0;
            if (!sz) break;
            i32 imm_s = i32(sext(((raw >> 25) << 5) | ((raw >> 7) & 31u), 12));
            e.kind = Kind::STORE; e.size = sz; e.addr = a + u32(imm_s);
            if ((sz == 2 && (e.addr & 1u)) || (sz == 4 && (e.addr & 3u))) e.trap = true;
            e.store_right = (sz == 1) ? (b & 0xffu) : (sz == 2) ? (b & 0xffffu) : b;
            int sh = int(e.addr & 3u) * 8;
            e.store_word = e.store_right << sh;
            e.store_mask = ((sz == 4) ? 0xfu : (sz == 2) ? 0x3u : 0x1u) << (e.addr & 3u);
            return;
        }
        case 0x13: {
            u32 v = 0; int shamt = int((raw >> 20) & 31u);
            switch (f3) {
                case 0: v = a + u32(imm_i); break;
                case 2: v = i32(a) < imm_i ? 1 : 0; break;
                case 3: v = a < u32(imm_i) ? 1 : 0; break;
                case 4: v = a ^ u32(imm_i); break;
                case 6: v = a | u32(imm_i); break;
                case 7: v = a & u32(imm_i); break;
                case 1: if ((raw >> 25) != 0) { e.trap = true; e.kind = Kind::ILLEGAL; return; } v = a << shamt; break;
                case 5: if ((raw >> 25) == 0) v = a >> shamt; else if ((raw >> 25) == 0x20) v = u32(i32(a) >> shamt); else { e.trap = true; e.kind = Kind::ILLEGAL; return; } break;
            }
            setrd(v); return;
        }
        case 0x33: {
            u32 v = 0;
            if (f7 == 1) {
                // M extension
                if (f3 <= 3) {
                    u32 mag;
                    if (f3 == 1) { i32 s = i32(b); mag = (s == std::numeric_limits<i32>::min()) ? 0x80000000u : u32(s < 0 ? -s : s); }
                    else mag = b;
                    e.iter_extra = std::max(1, bitlen(mag));
                    switch (f3) {
                        case 0: v = a * b; break;
                        case 1: v = u32((i64(i32(a)) * i64(i32(b))) >> 32); break;
                        case 2: v = u32((i64(i32(a)) * u64(b)) >> 32); break;
                        default: v = u32((u64(a) * u64(b)) >> 32); break;
                    }
                } else {
                    e.iter_extra = 32;
                    switch (f3) {
                        case 4: v = (b == 0) ? 0xffffffffu : (a == 0x80000000u && b == 0xffffffffu) ? a : u32(i32(a) / i32(b)); break;
                        case 5: v = (b == 0) ? 0xffffffffu : a / b; break;
                        case 6: v = (b == 0) ? a : (a == 0x80000000u && b == 0xffffffffu) ? 0 : u32(i32(a) % i32(b)); break;
                        default: v = (b == 0) ? a : a % b; break;
                    }
                }
                setrd(v); return;
            }
            if (f7 == 0 || (f7 == 0x20 && (f3 == 0 || f3 == 5))) {
                int sh = int(b & 31u);
                switch (f3) {
                    case 0: v = (f7 == 0x20) ? a - b : a + b; break;
                    case 1: v = a << sh; break;
                    case 2: v = i32(a) < i32(b) ? 1 : 0; break;
                    case 3: v = a < b ? 1 : 0; break;
                    case 4: v = a ^ b; break;
                    case 5: v = (f7 == 0x20) ? u32(i32(a) >> sh) : (a >> sh); break;
                    case 6: v = a | b; break;
                    case 7: v = a & b; break;
                }
                setrd(v); return;
            }
            break;
        }
        case 0x0f:
            if (f3 == 0) { e.kind = Kind::FENCE; return; }
            if (f3 == 1) { e.kind = Kind::FENCEI; return; }
            break;
        case 0x73:
            if (raw == 0x00100073u) { e.kind = Kind::EBREAK; return; }
            break;
        default: break;
        }
        e.kind = Kind::ILLEGAL; e.trap = true;
    }

    // ---------- address paths ----------
    // path 1 cached, 2 direct, 0 invalid
    static int path_of(u32 addr) { u32 n = addr >> 28; return (n == 1) ? 1 : (n == 2) ? 2 : 0; }
    static u32 phys_p(u32 addr) {
        u32 w = (addr >> 2) & 0xffffu;
        return (path_of(addr) == 2) ? (0x10000u | w) : w;
    }

    struct StoreEnt { u32 p=0; int path=0; u32 mask=0; u32 data=0; u32 addr=0; };
    struct Predictor { bool valid=false; u32 tag=0; u32 target=0; bool dir=false; };

    struct Core {
        std::array<u32,32> regs{};
        u32 pc = 0;
        bool halted = false;
        int retired = 0;
        int ckpt_index = 0;
        int last_ckpt_cycle = 0;
        u32 crc = 0xffffffffu;
        std::array<Predictor,16> pred{};
        std::deque<StoreEnt> fifo;
        // current instruction
        bool cur_valid = false;
        Exec cur;
        int cur_start = 0;
        int exec_cycle = 0;
        int earliest_retire = 0;
        u32 predicted_next = 0;
        int next_start = 4;
        // load state
        bool load_assessed = false;
        bool load_local = false;
        bool load_accepted = false;
        bool load_done = false;
        u32 load_word = 0;      // downstream aligned word (before saved merge) or forwarded word
        u32 saved_mask = 0;
        u32 saved_data = 0;
        int load_done_cycle = -1;
        // port
        int port_lock = 0; //0 none 1 load 2 store
        bool direct_offer = false;
        int cache_pop_from_full = -1;
        bool direct_offer_is_load = false;
    };
    std::array<Core,2> cores;

    // ---------- cache ----------
    struct Line { bool valid=false; bool dirty=false; u32 tag=0; std::array<u32,4> data{}; };
    std::array<std::array<Line,4>,8> cache{};
    std::array<std::array<bool,3>,8> plru{}; // per set tree bits
    void plru_touch(int set, int way) {
        // tree: bit0 root (0 -> victim in left pair 0/1), bit1 left, bit2 right
        if (way < 2) { plru[set][0] = true; plru[set][1] = (way == 0); }
        else { plru[set][0] = false; plru[set][2] = (way == 2); }
    }
    int plru_victim(int set) const {
        if (!plru[set][0]) return plru[set][1] ? 1 : 0;
        return plru[set][2] ? 3 : 2;
    }
    int find_way(int set, u32 tag) const {
        for (int w = 0; w < 4; ++w) if (cache[set][w].valid && cache[set][w].tag == tag) return w;
        return -1;
    }
    struct CacheSlot {
        bool valid=false; int core=0; bool is_write=false; u32 p=0; u32 mask=0; u32 data=0;
        int accept_cycle=0; int state=0; //0 lookup pending,1 wait refill,2 in refill,3 done scheduled
        int done_cycle=-1; u32 word=0; int way=-1; int set=0;
    };
    std::array<CacheSlot,2> slots;
    struct Refill {
        bool busy=false; int slot=-1; int set=0; int way=-1; u32 tag=0; u32 base_p=0;
        std::array<u32,4> buf{}; int got=0; bool offered=false; bool admitted=false; int install_cycle=-1;
        bool waiting_wb=false;
    };
    Refill refill;
    struct WbBuf {
        bool active=false; u32 base_p=0; std::array<u32,4> data{}; int cursor=0; int next_cycle=-1;
        bool staged_full=false; bool admitted=false; int beats_committed=0; bool transaction_done=false;
    };
    WbBuf wb;
    int miss_arb_turn = 0; // placeholder weighted arbiter
    int miss_arb_run = 0;

    // ---------- memory controller ----------
    struct Trans {
        int id=0; int port=0; bool is_write=false; u32 base_p=0; int beats=1; int beat=0;
        std::array<u32,4> masks{}; std::array<u32,4> datas{};
        int admitted=0; int bypassed=0;
        int dest_kind=0; //0 direct core load,1 cache refill,2 none(write)
        int dest_core=0;
        bool from_wb=false;
    };
    std::deque<Trans> queue;
    int next_trans_id = 1;
    int admit_ptr = 0;
    int burst_owner = -1;
    bool drain_writes = false;
    struct Bank {
        bool open=false; int row=0; int act_cycle=-100000; int next_col=-100000; int next_act=-100000;
        int last_rd_col=-100000; int last_wr_col=-100000; int last_activity=-100000; int idle_base=-100000; int pre_idle_base=-100000; bool col_since_act=false;
    };
    std::array<Bank,4> banks;
    int last_col_cycle = -100000; bool last_col_write=false; int last_col_bank=-1;
    int last_act_cycle_any = -100000; std::array<int,2> last_act_group{{-100000,-100000}};
    std::deque<int> act_history;
    bool powerdown=false; int wake_until=-100000; int idle_since=-5;
    int next_refresh=140; int refresh_debt=0; int refresh_cursor=0;
    std::array<int,4> refresh_until{{-100000,-100000,-100000,-100000}};
    std::array<bool,4> refresh_pending{{false,false,false,false}};
    std::array<int,4> mit_pending{{0,0,0,0}};
    struct Hot { bool valid=false; int row=0; int cnt=0; };
    std::array<std::array<Hot,4>,4> hot{};
    void on_bank_close(int b, int t) {
        int end = t; bool any = false;
        if (refresh_pending[b] && mit_pending[b] > 0) {
            end += std::max(REF_DEFER_DUR, MIT_DUR); refresh_pending[b] = false; --mit_pending[b]; any = true;
        } else {
            if (refresh_pending[b]) { end += REF_DEFER_DUR; refresh_pending[b] = false; any = true; }
            if (mit_pending[b] > 0) { end += MIT_DUR; --mit_pending[b]; any = true; }
        }
        if (any) refresh_until[b] = std::max(refresh_until[b], end);
    }
    struct Event {
        int cycle=0; bool is_write=false; u32 p=0; u32 mask=0; u32 data=0;
        int dest_kind=0; int dest_core=0; int beat=0; bool from_wb=false; u32 wb_base=0;
    };
    std::vector<Event> events;
    // port2 offers
    bool p2_refill_offer=false;
    // wb staging represented inside wb (staged_full)

    static int bank_of(u32 p){ return int((p>>6)&3u); }
    static int row_of(u32 p){ return int((p>>8)&0x1ffu); }

    void run() {
        records.clear(); timeout_flag = false;
        for (int t = 0; t <= CLK_LIMIT; ++t) {
            process_events(t);
            cache_step(t);
            power_step(t);
            refresh_step(t);
            cores_offer_step(t);
            admission_step(t);
            controller_step(t);
            bool over = cores_retire_step(t);
            if (over) return; // retirement cap timeout
            if (all_done()) return;
        }
        timeout_flag = true;
    }
    bool all_done() const {
        if (!cores[0].halted || !cores[1].halted) return false;
        if (!cores[0].fifo.empty() || !cores[1].fifo.empty()) return false;
        if (slots[0].valid || slots[1].valid || refill.busy || wb.active) return false;
        if (!queue.empty() || !events.empty()) return false;
        return true;
    }

    void refresh_step(int t) {
        if (t != next_refresh) return;
        if (powerdown) {
            refresh_debt = std::min(7, refresh_debt + 1);
            next_refresh = t + 124;
        } else {
            for (int b = 0; b < 4; ++b) {
                if (banks[b].open) {
                    bool hit_queued = false; bool rd_queued = false; bool any_queued = false;
                    for (auto &o : queue) {
                        u32 op = o.base_p + u32(o.beat);
                        if (bank_of(op) != b) continue;
                        any_queued = true;
                        if (row_of(op) == banks[b].row) hit_queued = true;
                        if (!o.is_write) rd_queued = true;
                    }
                    if (!hit_queued && (rd_queued || !any_queued)) refresh_pending[b] = true;
                } else refresh_until[b] = t + 19;
            }
            next_refresh = t + 141;
        }
    }
    void power_step(int t) {
        if (powerdown) return;
        bool all_closed = true;
        for (auto &b : banks) if (b.open) all_closed = false;
        bool idle = all_closed && queue.empty() && events.empty();
        if (!idle) { idle_since = std::numeric_limits<int>::min(); return; }
        if (idle_since == std::numeric_limits<int>::min()) idle_since = t - 1;
        if (t - idle_since >= PD_ENTRY) powerdown = true;
    }
    void process_events(int t) {
        std::vector<Event> keep;
        for (auto &ev : events) {
            if (ev.cycle > t) { keep.push_back(ev); continue; }
            if (ev.is_write) {
                u32 old = dmem[ev.p];
                u32 nv = old;
                for (int i = 0; i < 4; ++i) if (ev.mask & (1u<<i)) {
                    nv &= ~(0xffu << (8*i)); nv |= ev.data & (0xffu << (8*i));
                }
                dmem[ev.p] = nv;
                if (ev.from_wb && wb.active && wb.base_p == ev.wb_base) {
                    if (++wb.beats_committed >= 4) wb.active = false;
                }
            } else {
                u32 data = dmem[ev.p];
                if (ev.dest_kind == 0) {
                    Core &c = cores[ev.dest_core];
                    c.load_word = data; c.load_done = true; c.load_done_cycle = t;
                } else if (ev.dest_kind == 1) {
                    if (refill.busy) {
                        refill.buf[ev.beat] = data;
                        if (++refill.got >= 4) refill.install_cycle = t + 1;
                    }
                }
            }
        }
        events.swap(keep);
    }

    void cache_step(int t) {
        // refill install
        if (refill.busy && refill.install_cycle == t) {
            Line &ln = cache[refill.set][refill.way];
            ln.valid = true; ln.dirty = false; ln.tag = refill.tag; ln.data = refill.buf;
            plru_touch(refill.set, refill.way);
            CacheSlot &s = slots[refill.slot];
            s.state = 3; s.done_cycle = t + 1; s.way = refill.way;
            refill.busy = false; refill.install_cycle = -1; refill.offered = false; refill.admitted = false;
            p2_refill_offer = false;
        }
        // slot lookup / completion
        for (int i = 0; i < 2; ++i) {
            CacheSlot &s = slots[i];
            if (!s.valid) continue;
            if (s.state == 0 && t == s.accept_cycle + 1) {
                int set = int((s.p >> 2) & 7u); u32 tag = (s.p >> 5) & 0x7ffu;
                s.set = set;
                int w = find_way(set, tag);
                if (w >= 0) { s.state = 3; s.done_cycle = t; s.way = w; }
                else s.state = 1;
            }
            if (s.valid && s.state == 3 && t == s.done_cycle) {
                int set = s.set; int w = s.way;
                Line &ln = cache[set][w];
                plru_touch(set, w);
                if (s.is_write) {
                    u32 old = ln.data[s.p & 3u]; u32 nv = old;
                    for (int b = 0; b < 4; ++b) if (s.mask & (1u<<b)) { nv &= ~(0xffu<<(8*b)); nv |= s.data & (0xffu<<(8*b)); }
                    ln.data[s.p & 3u] = nv; ln.dirty = true;
                } else {
                    Core &c = cores[s.core];
                    c.load_word = ln.data[s.p & 3u]; c.load_done = false; c.load_done_cycle = t + 1;
                }
                s.valid = false;
            }
        }
        // refill arbitration
        if (!refill.busy) {
            // recheck waiting slots that may now hit
            for (int i = 0; i < 2; ++i) {
                CacheSlot &s = slots[i];
                if (s.valid && s.state == 1) {
                    int w = find_way(s.set, (s.p >> 5) & 0x7ffu);
                    if (w >= 0) { s.state = 3; s.done_cycle = t + 1; s.way = w; }
                }
            }
            int pick = -1;
            for (int k = 0; k < 2; ++k) {
                int i = (miss_arb_turn + k) & 1;
                if (slots[i].valid && slots[i].state == 1) { pick = i; break; }
            }
            if (pick >= 0) {
                CacheSlot &s = slots[pick];
                int set = s.set; u32 tag = (s.p >> 5) & 0x7ffu;
                u32 base_p = s.p & ~3u;
                // conflict with WB buffered line: wait until wb written back
                bool conflict = wb.active && wb.base_p == base_p;
                if (!conflict) {
                    int way = -1;
                    for (int w = 0; w < 4; ++w) if (!cache[set][w].valid) { way = w; break; }
                    if (way < 0) way = plru_victim(set);
                    Line &vic = cache[set][way];
                    if (!(vic.valid && vic.dirty) || !wb.active) {
                        if (vic.valid && vic.dirty) {
                            wb.active = true; wb.base_p = ((vic.tag << 5) | (u32(set) << 2));
                            wb.data = vic.data; wb.cursor = 0; wb.next_cycle = t + 1;
                            wb.staged_full = false; wb.admitted = false; wb.beats_committed = 0;
                        }
                        vic.valid = false; vic.dirty = false;
                        refill.busy = true; refill.slot = pick; refill.set = set; refill.way = way;
                        refill.tag = tag; refill.base_p = base_p; refill.got = 0; refill.offered = true; refill.admitted = false;
                        refill.install_cycle = -1;
                        s.state = 2;
                        p2_refill_offer = true;
                        miss_arb_turn = pick ^ 1;
                    }
                }
            }
        }
        // WB streaming to staging: one word per cycle
        if (wb.active && !wb.staged_full && wb.next_cycle == t) {
            ++wb.cursor;
            if (wb.cursor >= 4) wb.staged_full = true;
            else wb.next_cycle = t + 1;
        }
    }

    void start_instruction(int ci, int t) {
        Core &c = cores[ci];
        c.cur = decode(ci, c.pc, c.regs);
        c.cur_valid = true; c.cur_start = t;
        int fetch_extra = c.cur.cross ? 2 : 0;
        c.exec_cycle = t + fetch_extra;
        c.earliest_retire = c.exec_cycle + 1 + c.cur.iter_extra;
        // prediction for conditional branches
        c.predicted_next = c.cur.fall_pc;
        if (c.cur.conditional) {
            int idx = int((c.pc >> 1) & 0xfu);
            const Predictor &pr = c.pred[idx];
            if (pr.valid && pr.tag == c.pc && pr.dir) c.predicted_next = pr.target;
        }
        c.load_assessed = false; c.load_local = false; c.load_accepted = false; c.load_done = false;
        c.load_done_cycle = -1; c.saved_mask = 0; c.saved_data = 0;
    }

    void assess_load(Core &c) {
        // snapshot FIFO forwarding for aligned word
        u32 p = phys_p(c.cur.addr);
        int path = path_of(c.cur.addr);
        u32 mask = 0, data = 0;
        // iterate oldest to newest, newest overwrites: process in order
        for (auto &st : c.fifo) {
            bool match = (path == 0) ? ( (st.addr & ~3u) == (c.cur.addr & ~3u) ) : (st.path == path && st.p == p);
            if (!match) continue;
            for (int b = 0; b < 4; ++b) if (st.mask & (1u<<b)) {
                mask |= (1u<<b);
                data &= ~(0xffu<<(8*b)); data |= st.data & (0xffu<<(8*b));
            }
        }
        c.saved_mask = mask; c.saved_data = data;
        if (mask == 0xfu) { c.load_local = true; c.load_word = data; c.load_done = true; }
    }

    void cores_offer_step(int t) {
        for (int ci = 0; ci < 2; ++ci) {
            Core &c = cores[ci];
            c.direct_offer = false;
            if (c.halted) {
                // still may need to drain store FIFO below
            } else if (!c.cur_valid && t == c.next_start) {
                start_instruction(ci, t);
            }
            // assess load at exec cycle
            if (c.cur_valid && c.cur.kind == Kind::LOAD && !c.cur.trap && !c.load_assessed && t == c.exec_cycle) {
                assess_load(c); c.load_assessed = true;
            }
            bool load_pending = c.cur_valid && c.cur.kind == Kind::LOAD && !c.cur.trap && c.load_assessed && !c.load_local && !c.load_accepted;
            bool store_pending = !c.fifo.empty();
            int choose = 0;
            if (c.port_lock == 1 && load_pending) choose = 1;
            else if (c.port_lock == 2 && store_pending) choose = 2;
            else if (load_pending) choose = 1;
            else if (store_pending) choose = 2;
            if (!choose) { c.port_lock = 0; continue; }
            if (choose == 1) {
                int path = path_of(c.cur.addr);
                if (path == 0) {
                    c.load_accepted = true; c.load_done_cycle = t + 2; c.load_done = false; c.load_word = 0;
                    // mark done via a scheduled flag checked in retire: use load_done_cycle
                    c.port_lock = 0;
                } else if (path == 1) {
                    if (!slots[ci].valid) {
                        CacheSlot &s = slots[ci];
                        s.valid = true; s.core = ci; s.is_write = false; s.p = phys_p(c.cur.addr);
                        s.accept_cycle = t; s.state = 0; s.done_cycle = -1;
                        c.load_accepted = true; c.port_lock = 0;
                    } else c.port_lock = 1;
                } else {
                    c.direct_offer = true; c.direct_offer_is_load = true;
                }
            } else {
                StoreEnt &st = c.fifo.front();
                if (st.path == 0) {
                    c.fifo.pop_front(); c.port_lock = 0;
                } else if (st.path == 1) {
                    if (!slots[ci].valid) {
                        CacheSlot &s = slots[ci];
                        s.valid = true; s.core = ci; s.is_write = true; s.p = st.p; s.mask = st.mask; s.data = st.data;
                        s.accept_cycle = t; s.state = 0; s.done_cycle = -1;
                        if (int(c.fifo.size()) >= 4) c.cache_pop_from_full = t;
                        c.fifo.pop_front(); c.port_lock = 0;
                    } else c.port_lock = 2;
                } else {
                    c.direct_offer = true; c.direct_offer_is_load = false;
                }
            }
        }
    }

    void admission_step(int t) {
        struct Offer { int port; };
        // build offers
        // port2 chooses refill first, else wb write
        bool offers[3] = {false,false,false};
        offers[0] = cores[0].direct_offer;
        offers[1] = cores[1].direct_offer;
        bool p2_is_refill = false, p2_is_wb = false;
        if (p2_refill_offer && refill.busy && !refill.admitted) { offers[2] = true; p2_is_refill = true; }
        else if (wb.active && wb.staged_full && !wb.admitted) { offers[2] = true; p2_is_wb = true; }
        int free_slots = 8 - int(queue.size());
        int first_admitted = -1;
        for (int k = 0; k < 3 && free_slots > 0; ++k) {
            int port = (admit_ptr + k) % 3;
            if (!offers[port]) continue;
            Trans tr; tr.id = next_trans_id++; tr.port = port; tr.admitted = t;
            if (port < 2) {
                Core &c = cores[port];
                if (c.direct_offer_is_load) {
                    tr.is_write = false; tr.base_p = phys_p(c.cur.addr); tr.beats = 1;
                    tr.dest_kind = 0; tr.dest_core = port;
                    c.load_accepted = true; c.port_lock = 0;
                } else {
                    StoreEnt st = c.fifo.front();
                    tr.is_write = true; tr.base_p = st.p; tr.beats = 1; tr.masks[0] = st.mask; tr.datas[0] = st.data;
                    tr.dest_kind = 2;
                    c.fifo.pop_front(); c.port_lock = 0;
                }
            } else if (p2_is_refill) {
                tr.is_write = false; tr.base_p = refill.base_p; tr.beats = 4; tr.dest_kind = 1;
                refill.admitted = true; p2_refill_offer = false;
            } else if (p2_is_wb) {
                tr.is_write = true; tr.base_p = wb.base_p; tr.beats = 4; tr.dest_kind = 2; tr.from_wb = true;
                for (int i = 0; i < 4; ++i) { tr.masks[i] = 0xf; tr.datas[i] = wb.data[i]; }
                wb.admitted = true;
            }
            queue.push_back(tr);
            --free_slots;
            if (first_admitted < 0) first_admitted = port;
            offers[port] = false;
        }
        if (first_admitted >= 0) admit_ptr = (first_admitted + 1) % 3;
        if (first_admitted >= 0 && powerdown) {
            powerdown = false; wake_until = t + WAKE_ACT;
            if (refresh_debt > 0) {
                for (int b = 0; b < 4; ++b) refresh_until[b] = std::max(refresh_until[b], wake_until + 16 * refresh_debt);
                refresh_debt = 0;
            }
        }
        if (first_admitted >= 0) idle_since = std::numeric_limits<int>::min();
        // set locks for unadmitted direct offers
        for (int ci = 0; ci < 2; ++ci) {
            Core &c = cores[ci];
            if (c.direct_offer && ((ci == 0 && offers[0]) || (ci == 1 && offers[1]))) {
                c.port_lock = c.direct_offer_is_load ? 1 : 2;
            }
        }
    }

    bool col_timing_ready(const Trans& tr, int t) const {
        u32 p = tr.base_p + u32(tr.beat);
        int b = bank_of(p);
        if (t < banks[b].next_col) return false;
        if (tr.is_write && t < banks[b].act_cycle + T_RCD_WR) return false;
        if (last_col_bank >= 0) {
            int gap;
            if (last_col_write == tr.is_write) gap = ((last_col_bank >> 1) == (b >> 1)) ? T_CCD_L : T_CCD_S;
            else gap = last_col_write ? T_WTR : T_RTW;
            if (t < last_col_cycle + gap) return false;
        }
        return true;
    }
    bool dep_blocked(const Trans& tr) const {
        for (auto &o : queue) {
            if (o.id == tr.id) break;
            if (o.admitted > tr.admitted || (o.admitted == tr.admitted && o.id > tr.id)) continue;
            // older entry same 16B line, at least one write
            if (((o.base_p >> 2) == (tr.base_p >> 2)) && (o.is_write || tr.is_write)) return true;
        }
        return false;
    }

    bool is_bank_head(const Trans& tr) const {
        int b = bank_of(tr.base_p + u32(tr.beat));
        for (auto &o : queue) {
            if (o.id == tr.id) return true;
            if (bank_of(o.base_p + u32(o.beat)) == b) return false;
        }
        return true;
    }
    int burst_bank() const {
        if (burst_owner < 0) return -1;
        for (auto &o : queue) if (o.id == burst_owner) return bank_of(o.base_p + u32(o.beat));
        return -1;
    }
    void controller_step(int t) {
        // write drain hysteresis
        int wr = 0, rd = 0;
        for (auto &tr : queue) (tr.is_write ? wr : rd)++;
        if (!drain_writes && (wr >= WRITE_HIGH || (wr > 0 && rd == 0))) drain_writes = true;
        if (drain_writes && wr <= WRITE_LOW) drain_writes = false;
        // try column
        {
            std::vector<Trans*> cand;
            for (auto &tr : queue) if (tr.admitted < t) cand.push_back(&tr);
            std::sort(cand.begin(), cand.end(), [&](Trans* x, Trans* y){
                bool xp = (x->is_write == drain_writes), yp = (y->is_write == drain_writes);
                if (xp != yp) return xp > yp;
                if (x->admitted != y->admitted) return x->admitted < y->admitted;
                return x->id < y->id;
            });
            for (Trans* tp : cand) {
                Trans &tr = *tp;
                if (burst_owner >= 0 && burst_owner != tr.id) continue;
                bool tr_is_head = is_bank_head(tr);
                if (!tr_is_head && tr.beats > 1) continue;
                if (!tr_is_head) {
                    int hb = bank_of(tr.base_p + u32(tr.beat));
                    const Trans* head = nullptr;
                    for (auto &o : queue) if (bank_of(o.base_p + u32(o.beat)) == hb) { head = &o; break; }
                    if (head && t - head->admitted >= (tr.is_write ? AGE_BYPASS_WR : AGE_BYPASS)) continue;
                    if (head && !tr.is_write && head->bypassed >= MAX_BYPASS) continue;
                    if (head && tr.is_write && !head->is_write) continue;
                }
                u32 p = tr.base_p + u32(tr.beat);
                int b = bank_of(p), r = row_of(p);
                if (!banks[b].open || banks[b].row != r) continue;
                if (!col_timing_ready(tr, t)) continue;
                if (dep_blocked(tr)) continue;
                // issue column
                if (!tr_is_head) {
                    for (auto &o : queue) if (bank_of(o.base_p + u32(o.beat)) == b) { ++o.bypassed; break; }
                }
                banks[b].last_activity = t; banks[b].idle_base = tr.is_write ? t - 1 : t;
                if (!banks[b].col_since_act || tr.admitted > banks[b].act_cycle) banks[b].pre_idle_base = tr.is_write ? t - 1 : t;
                banks[b].col_since_act = true;
                banks[b].next_col = std::max(banks[b].next_col, t + 1);
                if (tr.is_write) banks[b].last_wr_col = t; else banks[b].last_rd_col = t;
                last_col_cycle = t; last_col_write = tr.is_write; last_col_bank = b;
                Event ev; ev.p = p; ev.beat = tr.beat; ev.from_wb = tr.from_wb; ev.wb_base = tr.base_p;
                if (tr.is_write) {
                    ev.is_write = true; ev.cycle = t + WRITE_LAT; ev.mask = tr.masks[tr.beat]; ev.data = tr.datas[tr.beat];
                } else {
                    ev.is_write = false; ev.cycle = t + READ_LAT; ev.dest_kind = tr.dest_kind; ev.dest_core = tr.dest_core;
                }
                events.push_back(ev);
                ++tr.beat;
                if (tr.beat >= tr.beats) {
                    if (burst_owner == tr.id) burst_owner = -1;
                    // erase by id
                    for (auto it = queue.begin(); it != queue.end(); ++it) if (it->id == tr.id) { queue.erase(it); break; }
                } else burst_owner = tr.id;
                return;
            }
        }
        // try activate
        {
            std::vector<Trans*> cand;
            for (auto &tr : queue) if (tr.admitted < t) cand.push_back(&tr);
            std::sort(cand.begin(), cand.end(), [](Trans* x, Trans* y){
                if (x->admitted != y->admitted) return x->admitted < y->admitted;
                return x->id < y->id;
            });
            for (Trans* tp : cand) {
                Trans &tr = *tp;
                u32 p = tr.base_p + u32(tr.beat);
                int b = bank_of(p), r = row_of(p), g = b >> 1;
                if (banks[b].open) continue;
                if (!is_bank_head(tr)) continue;
                if (burst_owner >= 0 && burst_owner != tr.id && burst_bank() == b) continue;
                if (t < banks[b].next_act) continue;
                if (t < wake_until) continue;
                if (t < refresh_until[b]) continue;
                if (t < last_act_group[g] + T_RRD_L) continue;
                if (t < last_act_group[g ^ 1] + T_RRD_S) continue;
                if (t < last_act_cycle_any + 1) continue;
                // FAW: at most 4 acts in window
                std::deque<int> hist = act_history;
                while (!hist.empty() && hist.front() <= t - T_FAW) hist.pop_front();
                if (int(hist.size()) >= 4) continue;
                banks[b].open = true; banks[b].row = r; banks[b].act_cycle = t;
                banks[b].next_col = t + T_RCD; banks[b].last_activity = t; banks[b].idle_base = t; banks[b].pre_idle_base = t; banks[b].col_since_act = false;
                last_act_group[g] = t; last_act_cycle_any = t;
                act_history = hist; act_history.push_back(t);
                {
                    auto &tab = hot[b]; int idx = -1, inv = -1;
                    for (int i = 0; i < 4; ++i) {
                        if (tab[i].valid && tab[i].row == r) idx = i;
                        if (!tab[i].valid && inv < 0) inv = i;
                    }
                    if (idx >= 0) {
                        if (tab[idx].cnt < 127) ++tab[idx].cnt;
                        if (tab[idx].cnt >= HOT_THRESH) { ++mit_pending[b]; tab[idx].cnt -= HOT_SUB; }
                    } else if (inv >= 0) {
                        tab[inv].valid = true; tab[inv].row = r; tab[inv].cnt = 1;
                    } else {
                        for (int i = 0; i < 4; ++i) if (tab[i].cnt > 0) --tab[i].cnt;
                    }
                }
                return;
            }
        }
        // auto precharge on open-row idle expiry
        for (int b = 0; b < 4; ++b) {
            if (!banks[b].open) continue;
            if (t < banks[b].idle_base + AUTO_PRE_IDLE) continue;
            bool queued = false;
            for (auto &o : queue) if (o.admitted < t && bank_of(o.base_p + u32(o.beat)) == b) { queued = true; break; }
            if (queued) continue;
            if (t < banks[b].act_cycle + T_RAS) continue;
            if (t < banks[b].last_rd_col + T_RTP) continue;
            if (t < banks[b].last_wr_col + T_WR_TO_PRE) continue;
            banks[b].open = false; on_bank_close(b, t);
            banks[b].next_act = std::max(t + T_RP, banks[b].act_cycle + T_RC);
            banks[b].last_activity = t;
            return;
        }
        // try precharge
        {
            std::vector<Trans*> cand;
            for (auto &tr : queue) if (tr.admitted < t) cand.push_back(&tr);
            std::sort(cand.begin(), cand.end(), [](Trans* x, Trans* y){
                if (x->admitted != y->admitted) return x->admitted < y->admitted;
                return x->id < y->id;
            });
            for (Trans* tp : cand) {
                Trans &tr = *tp;
                u32 p = tr.base_p + u32(tr.beat);
                int b = bank_of(p), r = row_of(p);
                if (!banks[b].open || banks[b].row == r) continue;
                if (!is_bank_head(tr)) continue;
                {
                    bool rd_hit_pending = false; bool wr_hit_pending = false;
                    for (auto &o : queue) if (o.id != tr.id && o.admitted < t) {
                        u32 op = o.base_p + u32(o.beat);
                        if (bank_of(op) == b && row_of(op) == banks[b].row) { if (o.is_write) wr_hit_pending = true; else rd_hit_pending = true; }
                    }
                    if (rd_hit_pending && tr.bypassed < MAX_BYPASS && t - tr.admitted < AGE_BYPASS) continue;
                    if (wr_hit_pending && tr.is_write && t - tr.admitted < AGE_BYPASS_WR) continue;
                }
                if (burst_owner >= 0 && burst_owner != tr.id && burst_bank() == b) continue;
                if (t < banks[b].act_cycle + T_RAS) continue;
                if (t < banks[b].pre_idle_base + (tr.is_write ? 4 : PRE_IDLE)) continue;
                if (t < banks[b].last_rd_col + T_RTP) continue;
                if (t < banks[b].last_wr_col + T_WR_TO_PRE) continue;
                banks[b].open = false; on_bank_close(b, t);
                banks[b].next_act = std::max(t + T_RP, banks[b].act_cycle + T_RC);
                banks[b].last_activity = t;
                return;
            }
        }
    }

    u32 load_extract(const Core& c) const {
        u32 word = c.load_word;
        if (!c.load_local) {
            for (int b = 0; b < 4; ++b) if (c.saved_mask & (1u<<b)) {
                word &= ~(0xffu<<(8*b)); word |= c.saved_data & (0xffu<<(8*b));
            }
        }
        int sh = int(c.cur.addr & 3u) * 8;
        if (c.cur.size == 1) {
            u32 v = (word >> sh) & 0xffu;
            return c.cur.load_signed ? sext(v, 8) : v;
        }
        if (c.cur.size == 2) {
            u32 v = (word >> sh) & 0xffffu;
            return c.cur.load_signed ? sext(v, 16) : v;
        }
        return word;
    }

    // returns true if run should stop (timeout cap)
    bool cores_retire_step(int t) {
        for (int ci = 0; ci < 2; ++ci) {
            Core &c = cores[ci];
            // invalid-region load completion by cycle
            if (c.cur_valid && c.cur.kind == Kind::LOAD && c.load_accepted && !c.load_done && c.load_done_cycle == t) {
                c.load_done = true;
            }
            if (!c.cur_valid || c.halted) continue;
            if (t < c.earliest_retire) continue;
            const Exec &e = c.cur;
            if (e.kind == Kind::EBREAK) { c.halted = true; c.cur_valid = false; continue; }
            if (e.trap || e.kind == Kind::ILLEGAL) {
                c.pc = 0; c.cur_valid = false; c.next_start = t + 1 + 2; continue;
            }
            if (e.kind == Kind::LOAD && !c.load_done) continue;
            if (e.kind == Kind::STORE && int(c.fifo.size()) >= 4) continue;
            if (e.kind == Kind::STORE && t == c.cache_pop_from_full) continue;
            if ((e.kind == Kind::FENCE || e.kind == Kind::FENCEI) && !c.fifo.empty()) continue;
            if (c.retired >= RET_LIMIT) { timeout_flag = true; return true; }
            // retire
            u32 operand = 0; bool is_mem = (e.kind == Kind::LOAD || e.kind == Kind::STORE);
            if (e.kind == Kind::LOAD) {
                operand = load_extract(c);
                if (e.rd != 0) c.regs[e.rd] = operand;
            } else if (e.kind == Kind::STORE) {
                operand = e.store_right;
                StoreEnt st; st.path = path_of(e.addr); st.p = phys_p(e.addr); st.mask = e.store_mask; st.data = e.store_word; st.addr = e.addr;
                c.fifo.push_back(st);
            } else if (e.wr && e.rd != 0) {
                c.regs[e.rd] = e.result;
            }
            c.regs[0] = 0;
            // CRC
            crc_feed_word(c.crc, e.pc);
            crc_feed_word(c.crc, e.next_pc);
            crc_feed_word(c.crc, e.encoding);
            if (is_mem) { crc_feed_word(c.crc, e.addr); crc_feed_word(c.crc, operand); }
            ++c.retired;
            // predictor training
            if (e.conditional) {
                int idx = int((e.pc >> 1) & 0xfu);
                c.pred[idx].valid = true; c.pred[idx].tag = e.pc; c.pred[idx].target = e.branch_target; c.pred[idx].dir = e.taken;
            }
            // bubbles
            int bubble = 0;
            if (e.kind == Kind::FENCEI) bubble = 2;
            else if (c.predicted_next != e.next_pc) bubble = 2;
            c.pc = e.next_pc;
            c.cur_valid = false;
            c.next_start = t + 1 + bubble;
            if (c.retired % 256 == 0) {
                DeviceVP::Record rec;
                rec.id = (u32(c.ckpt_index) << 1) | u32(ci);
                rec.delta = u32(t - c.last_ckpt_cycle);
                rec.crc = c.crc ^ 0xffffffffu;
                records.push_back(rec);
                ++c.ckpt_index;
                c.last_ckpt_cycle = t;
            }
        }
        return false;
    }
};

} // namespace

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name) {
    target.register_b_transport(this, &DeviceVP::transport);
}

void DeviceVP::reset_all() {
    for (auto &core : imem) core.fill(0);
    dmem.fill(0);
    records.clear();
    done = false; timeout = false;
}

void DeviceVP::run_sim() {
    Sim sim(imem, dmem, records, timeout);
    sim.run();
    done = true;
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    auto *data = tx.get_data_ptr();
    std::uint32_t addr = std::uint32_t(tx.get_address());
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) value |= std::uint32_t(data[i]) << (8 * i);
    bool is_write = tx.get_command() == tlm::TLM_WRITE_COMMAND;
    std::uint32_t out = 0;
    if (is_write) {
        if (addr < 0x4000u) {
            imem[0][addr / 4] = value;
        } else if (addr >= 0x4000u && addr < 0x8000u) {
            imem[1][(addr - 0x4000u) / 4] = value;
        } else if ((addr & 0xfffc0000u) == 0x10000000u) {
            dmem[(addr >> 2) & 0xffffu] = value;
        } else if ((addr & 0xfffc0000u) == 0x20000000u) {
            dmem[0x10000u | ((addr >> 2) & 0xffffu)] = value;
        } else if (addr == 0x40000000u) {
            if (value & 2u) reset_all();
            if (value & 1u) run_sim();
        }
    } else {
        if (addr == 0x40000004u) {
            out = 200000u;
        } else if (addr == 0x40000008u) {
            out = (done ? 1u : 0u) | (timeout ? 2u : 0u) | (std::uint32_t(records.size() & 0xffu) << 8);
        } else if (addr >= 0x40000100u && addr < 0x40000100u + 64u * 16u) {
            std::uint32_t off = addr - 0x40000100u;
            std::uint32_t idx = off / 16u;
            std::uint32_t word = (off % 16u) / 4u;
            if (idx < records.size()) {
                out = (word == 0) ? records[idx].id : (word == 1) ? records[idx].delta : (word == 2) ? records[idx].crc : 0u;
            }
        }
        for (int i = 0; i < 4; ++i) data[i] = (out >> (8 * i)) & 0xffu;
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
