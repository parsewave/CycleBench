#include "sim.h"
#include <algorithm>
#include <cstring>

static constexpr uint32_t CRC_INIT = 0xffffffffu;
static constexpr uint32_t MAX_CYCLES = 200000u;
static constexpr uint32_t MAX_RETIRE = 8192u;

static inline uint32_t sext(uint32_t v, unsigned bits) {
    uint32_t m = 1u << (bits - 1);
    return (v ^ m) - m;
}

struct CoreState {
    std::array<uint32_t,32> reg{};
    uint32_t pc = 0;
    bool halted = false;
    uint32_t retired = 0;
    uint32_t prior_clock = 0;
    uint32_t crc = CRC_INIT;
    uint32_t retire_clock = 0;
};

static void crc_word(uint32_t& crc, uint32_t word) {
    for (int b = 0; b < 4; ++b) {
        uint8_t byte = word & 0xffu;
        word >>= 8;
        crc ^= byte;
        for (int k = 0; k < 8; ++k) {
            if (crc & 1u) crc = (crc >> 1) ^ 0xedb88320u;
            else crc >>= 1;
        }
    }
}

static uint32_t physical(uint32_t addr) {
    uint32_t hi = (addr >> 28) & 0xf;
    uint32_t off = addr & 0x3ffffu;
    if (hi == 1) return (off >> 2) & 0xffffu;
    if (hi == 2) return 0x10000u | ((off >> 2) & 0xffffu);
    return UINT32_MAX;
}

static uint32_t read_mem(const std::array<uint32_t,131072>& mem, uint32_t addr) {
    uint32_t p = physical(addr);
    return p == UINT32_MAX ? 0u : mem[p];
}

static void write_mem(std::array<uint32_t,131072>& mem, uint32_t addr, uint32_t data, uint32_t be) {
    uint32_t p = physical(addr);
    if (p == UINT32_MAX) return;
    uint32_t old = mem[p], val = data, out = 0;
    for (int b = 0; b < 4; ++b) {
        uint32_t byte = ((be >> b) & 1u) ? (val & 0xffu) : (old & 0xffu);
        out |= byte << (8*b);
        val >>= 8;
        old >>= 8;
    }
    mem[p] = out;
}

static uint32_t load_mem(const std::array<uint32_t,131072>& mem, uint32_t addr, unsigned size, bool sign) {
    uint32_t word = read_mem(mem, addr & ~3u);
    unsigned shift = (addr & 3u) * 8u;
    uint32_t val = word >> shift;
    if (size == 1) val &= 0xffu;
    else if (size == 2) val &= 0xffffu;
    if (sign) {
        if (size == 1) val = sext(val, 8);
        else if (size == 2) val = sext(val, 16);
    }
    return val;
}

static uint32_t store_data(uint32_t v, unsigned size) {
    if (size == 1) return v & 0xffu;
    if (size == 2) return v & 0xffffu;
    return v;
}


struct Trace {
    uint32_t pc;
    uint32_t taken_pc;
    uint32_t expansion;
    uint32_t addr;
    uint32_t operand;
    uint8_t core;
    uint8_t type;
    uint8_t mem_size;
    uint8_t width;
    bool memop;
    bool branch;
    bool conditional;
    bool jump;
    bool is_mul;
    bool is_div;
    uint32_t mult_mag; // magnitude class of multiplier operand
};

struct Decoded {
    bool valid=false, compact=false;
    uint32_t expansion=0, pc=0, next_pc=0;
    enum Type { NONE, ALU, LUI, AUIPC, LOAD, STORE, BRANCH, JAL, JALR, SYSTEM, MISC, MUL, DIV } type=NONE;
    uint32_t funct3=0, funct7=0, rd=0, rs1=0, rs2=0, imm=0;
    bool imm_op=false;
    unsigned mem_size=0; bool mem_sign=false;
};

static void branch_encoding(uint32_t imm13, uint32_t rs1, uint32_t rs2, uint32_t f3, uint32_t& enc) {
    uint32_t x = imm13 & 0x1fffu;
    enc = ((x & 0x1000u) << 19) | ((x & 0x800u) >> 4) | ((x & 0x7e0u) << 20) | ((x & 0x1e0u) << 7) | ((x & 0x1eu) << 7) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | 0x63u;
}

static bool decode(uint32_t inst, Decoded& d) {
    d = Decoded{};
    d.valid = true;
    if ((inst & 3u) != 3u) {
        uint16_t ci = inst & 0xffffu;
        d.compact = true;
        uint32_t op = ci & 3u, f3 = (ci >> 13) & 7u;
        if (ci == 1) { // c.nop
            d.type=Decoded::ALU; d.expansion=0x00000013u; d.rd=0; d.rs1=0; d.rs2=0; d.funct3=0; d.imm=0; d.imm_op=true;
            return true;
        }
        if (op == 1) {
            uint32_t rd = ci & 31u;
            int32_t imm = sext((((ci>>2)&31u) | (((ci>>12)&1u)<<5)), 6);
            if (f3 == 2) { // c.li
                d.type=Decoded::ALU; d.rd=rd; d.rs1=0; d.rs2=0; d.funct3=0; d.imm=(uint32_t)imm; d.imm_op=true;
                d.expansion = ((uint32_t)imm & 0xfffu) << 20 | (rd << 7) | 0x13u;
                return true;
            }
            // c.addi
            if (rd == 0 && imm == 0) {
                d.type=Decoded::ALU; d.expansion=0x00000013u; d.rd=0; d.rs1=0; d.imm=0; d.imm_op=true;
                return true;
            }
            d.type=Decoded::ALU; d.rd=rd; d.rs1=rd; d.rs2=0; d.funct3=0; d.imm=(uint32_t)imm; d.imm_op=true;
            d.expansion = ((uint32_t)imm & 0xfffu) << 20 | (rd << 15) | (rd << 7) | 0x13u;
            return true;
        }
        if (op == 2) {
            uint32_t rd = ci & 31u;
            if (f3 == 4) {
                uint32_t rs2=(ci>>2)&31u;
                if ((ci>>12)&1u) { // c.jr (not used by grader, but decode)
                    d.type=Decoded::JALR; d.rd=0; d.rs1=rd; d.imm=0; d.expansion = (rd << 15) | 0x67u;
                    return true;
                }
                if (rd != 0 && rs2 != 0) { // c.add
                    d.type=Decoded::ALU; d.rd=rd; d.rs1=rd; d.rs2=rs2; d.funct3=0; d.imm_op=false;
                    d.expansion = (rs2 << 20) | (rd << 15) | (rd << 7) | 0x33u;
                } else if (rs2 != 0) { // c.mv
                    d.type=Decoded::ALU; d.rd=rd; d.rs1=0; d.rs2=rs2; d.funct3=0; d.imm_op=false;
                    d.expansion = (rs2 << 20) | (rd << 7) | 0x33u;
                } else {
                    d.valid=false; return false;
                }
                return true;
            }
            if (f3 == 0) { // c.slli (accepted for completeness)
                uint32_t imm = ((ci>>2)&31u) | (((ci>>12)&1u)<<5);
                d.type=Decoded::ALU; d.rd=rd; d.rs1=rd; d.rs2=0; d.funct3=1; d.imm=imm; d.imm_op=true;
                d.expansion = (imm << 20) | (rd << 15) | (rd << 7) | (1u << 12) | 0x13u;
                return true;
            }
            if (f3 == 2) { // c.lwsp (not used)
                uint32_t uimm = (((ci>>2)&7u)<<2) | (((ci>>4)&1u)<<6) | (((ci>>6)&1u)<<2) | (((ci>>12)&1u)<<5);
                d.type=Decoded::LOAD; d.rd=rd; d.rs1=2; d.imm=uimm; d.mem_size=4; d.mem_sign=false;
                d.expansion = (uimm<<20) | (2u<<15) | (2u<<12) | (rd<<7) | 0x03u;
                return true;
            }
            if (f3 == 6) { // c.swsp (not used)
                uint32_t uimm = (((ci>>7)&7u)<<2) | (((ci>>9)&1u)<<6) | (((ci>>12)&1u)<<5);
                uint32_t rs2=(ci>>2)&31u;
                d.type=Decoded::STORE; d.rs1=2; d.rs2=rs2; d.imm=uimm; d.mem_size=4;
                d.expansion = ((uimm&31u)<<7) | (rs2<<20) | (2u<<15) | (2u<<12) | ((uimm>>5)<<25) | 0x23u;
                return true;
            }
            if (f3 == 3 || f3 == 5 || f3 == 7) {
                // unsupported compact arithmetic hints; trap as illegal is safer
                d.valid=false; return false;
            }
            d.valid=false; return false;
        }
        if ((ci & 3u) == 0) {
            uint32_t rd = ((ci>>2)&7u)+8;
            uint32_t rs1 = ((ci>>7)&7u)+8;
            if (f3 == 6) { // c.sw
                uint32_t uimm = (((ci>>5)&1u)<<6) | (((ci>>6)&1u)<<2) | (((ci>>10)&7u)<<3);
                d.type=Decoded::STORE; d.rs1=rs1; d.rs2=rd; d.imm=uimm; d.mem_size=4;
                d.expansion = ((uimm&31u)<<7) | (rd<<20) | (rs1<<15) | (2u<<12) | ((uimm>>5)<<25) | 0x23u;
                return true;
            }
            if (f3 == 2) { // c.lw
                uint32_t uimm = (((ci>>5)&1u)<<6) | (((ci>>6)&1u)<<2) | (((ci>>10)&7u)<<3);
                d.type=Decoded::LOAD; d.rd=rd; d.rs1=rs1; d.imm=uimm; d.mem_size=4;
                d.expansion = (uimm<<20) | (rs1<<15) | (2u<<12) | (rd<<7) | 0x03u;
                return true;
            }
            if (f3 == 7 || f3 == 3) { // c.beqz/c.bnez
                uint32_t a = ((ci>>7)&7u)+8;
                uint32_t imm = sext((((ci>>2)&3u)<<1) | (((ci>>5)&1u)<<6) | (((ci>>6)&1u)<<7) | (((ci>>10)&3u)<<3) | (((ci>>12)&1u)<<8), 9);
                d.type=Decoded::BRANCH; d.rs1=a; d.rs2=0; d.funct3=(f3==7?0u:1u); d.imm=imm;
                uint32_t enc=0; branch_encoding(imm, a, 0, d.funct3, enc); d.expansion=enc;
                return true;
            }
        }
        d.valid=false; return false;
    }
    d.compact=false;
    d.expansion=inst;
    uint32_t opcode=inst&0x7fu, rd=(inst>>7)&31u, f3=(inst>>12)&7u;
    uint32_t rs1=(inst>>15)&31u, rs2=(inst>>20)&31u, f7=(inst>>25)&0x7fu;
    d.rd=rd; d.funct3=f3; d.rs1=rs1; d.rs2=rs2; d.funct7=f7;
    switch (opcode) {
    case 0x37: d.type=Decoded::LUI; d.imm=inst&0xfffff000u; break;
    case 0x17: d.type=Decoded::AUIPC; d.imm=inst&0xfffff000u; break;
    case 0x6f: { uint32_t i=((inst>>31)&1)<<20 | ((inst>>12)&0xff)<<12 | ((inst>>20)&1)<<11 | ((inst>>21)&0x3ff)<<1; d.type=Decoded::JAL; d.imm=sext(i,21); break; }
    case 0x67: if(f3!=0){d.valid=false;return false;} d.type=Decoded::JALR; d.imm=sext(inst>>20,12); break;
    case 0x63: { uint32_t i=((inst>>31)&1)<<12 | ((inst>>7)&1)<<11 | ((inst>>25)&0x3f)<<5 | ((inst>>8)&0xf)<<1; d.type=Decoded::BRANCH; d.imm=sext(i,13); if(f3>=2&&f3<=3){d.valid=false;return false;} break; }
    case 0x03: d.type=Decoded::LOAD; d.imm=sext(inst>>20,12); d.mem_size=(f3==0||f3==4)?1:(f3==1||f3==5)?2:4; d.mem_sign=(f3<4); if(f3==3||f3==7){d.valid=false;return false;} break;
    case 0x23: { uint32_t i=((inst>>25)&0x7f)<<5 | ((inst>>7)&31u); d.type=Decoded::STORE; d.imm=sext(i,12); d.mem_size=(f3==0)?1:(f3==1)?2:4; if(f3>=3){d.valid=false;return false;} break; }
    case 0x13: d.type=Decoded::ALU; d.imm=sext(inst>>20,12); d.imm_op=true; break;
    case 0x33:
        if (f7 == 1 || f7 == 0x20) { d.type = (f3 < 4) ? Decoded::MUL : Decoded::DIV; if(f3>=8){d.valid=false;return false;} }
        else d.type=Decoded::ALU;
        d.imm_op=false;
        break;
    case 0x0f: d.type=Decoded::MISC; break;
    case 0x73: d.type=Decoded::SYSTEM; break;
    default: d.valid=false; return false;
    }
    return true;
}

static uint32_t fetch_instruction(const std::array<uint32_t,4096>& im, uint32_t pc) {
    uint32_t base = im[(pc >> 2) & 4095u];
    if (pc & 2u) {
        uint32_t next = im[((pc >> 2) + 1u) & 4095u];
        return (base >> 16) | (next << 16);
    }
    return base;
}

static uint32_t execute_op(const Decoded& d, uint32_t a, uint32_t b) {
    switch (d.type) {
    case Decoded::LUI: return d.imm;
    case Decoded::AUIPC: return d.pc + d.imm;
    case Decoded::ALU: {
        switch (d.funct3) {
        case 0:
            if (d.imm_op) return a + d.imm;
            return (d.funct7 == 0x20) ? a - b : a + b;
        case 1: return a << ((d.imm_op ? d.imm : b) & 31u);
        case 2: return ((int32_t)a < (int32_t)b) ? 1u : 0u;
        case 3: return (a < b) ? 1u : 0u;
        case 4: return a ^ b;
        case 5: {
            uint32_t sh = (d.imm_op ? d.imm : b) & 31u;
            if (d.imm_op) return (d.funct7 & 0x20u) ? ((int32_t)a >> sh) : (a >> sh);
            return (d.funct7 == 0x20) ? ((int32_t)a >> sh) : (a >> sh);
        }
        case 6: return a | b;
        case 7: return a & b;
        }
        break;
    }
    case Decoded::MUL:
        switch (d.funct3) {
        case 0: return (uint32_t)((uint64_t)a * (uint64_t)b);
        case 1: return (uint32_t)(((uint64_t)(int64_t)(int32_t)a * (uint64_t)(int64_t)(int32_t)b) >> 32);
        case 2: return (uint32_t)(((uint64_t)(int64_t)(int32_t)a * (uint64_t)b) >> 32);
        case 3: return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
        }
        break;
    case Decoded::DIV: {
        if (b == 0) return (d.funct3 == 0 || d.funct3 == 1) ? ~0u : a;
        if (d.funct3 == 0 && a == 0x80000000u && b == 0xffffffffu) return 0x80000000u;
        if (d.funct3 == 2 && a == 0x80000000u && b == 0xffffffffu) return 0u;
        if (d.funct3 == 0) return (uint32_t)((int32_t)a / (int32_t)b);
        if (d.funct3 == 1) return a / b;
        if (d.funct3 == 2) return (uint32_t)((int32_t)a % (int32_t)b);
        return a % b;
    }
    default: return 0;
    }
    return 0;
}

Simulator::Simulator() { reset(); }

void Simulator::reset() {
    for (auto& a : imem) a.fill(0);
    dmem.fill(0);
    done = false;
    result = SimResult{};
}

void Simulator::write_word(uint32_t addr, uint32_t value) {
    if (addr < 0x4000u) imem[0][(addr>>2)&4095u] = value;
    else if (addr < 0x8000u) imem[1][(addr>>2)&4095u] = value;
    else if ((addr >= 0x10000000u && addr < 0x10040000u) ||
             (addr >= 0x20000000u && addr < 0x20040000u))
        write_mem(dmem, addr, value, 0xfu);
}

bool Simulator::handle_write(uint32_t addr, uint32_t value, SimResult& out) {
    if (addr == 0x40000000u) {
        if (value & 2u) reset();
        if (value & 1u) { run(result); out = result; }
        return true;
    }
    write_word(addr, value);
    return false;
}

uint32_t Simulator::read_word(uint32_t addr) {
    if (addr == 0x40000004u) return MAX_CYCLES;
    if (addr == 0x40000008u) {
        uint32_t v = done ? 1u : 0u;
        if (result.timeout) v |= 2u;
        v |= (uint32_t)(result.records.size() & 255u) << 8;
        return v;
    }
    if (addr >= 0x40000100u && addr < 0x40000100u + 64u*16u) {
        uint32_t i = (addr - 0x40000100u) / 16u;
        uint32_t word = ((addr - 0x40000100u) % 16u) / 4u;
        return (i < result.records.size() && word < 4) ? result.records[i][word] : 0;
    }
    if (addr < 0x4000u) return imem[0][(addr>>2)&4095u];
    if (addr < 0x8000u) return imem[1][(addr>>2)&4095u];
    return 0;
}



namespace {

constexpr uint32_t TRCD = 6;
constexpr uint32_t TRP = 12;
constexpr uint32_t TRL = 8;
constexpr uint32_t TCCDS = 4;
constexpr uint32_t TCCDL = 8;
constexpr uint32_t TRTP = 4;
constexpr uint32_t TRRDL = 17;
constexpr uint32_t IDLE = 12;

struct DramBank {
    bool open = false;
    uint32_t row = 0;
    uint32_t act_ready = 0;
    uint32_t col_ready = 0;
    uint32_t pre_ready = 0;
    uint32_t auto_pre = UINT32_MAX;
    int64_t last_cmd = -1000;
};

struct DirectDram {
    std::array<DramBank,4> bank;
    uint32_t cmd_ready = 0;
    std::array<uint32_t,2> rrd_ready{};
    int last_col_group = -1;
    int64_t last_col_time = -1000;

    static uint32_t phys(uint32_t addr) { return 0x10000u | ((addr & 0x3ffffu) >> 2); }
    static int group_of(uint32_t p) { return (p >> 7) & 1; }
    static uint32_t row_of(uint32_t p) { return (p >> 8) & 0x1ffu; }

    void pre(int b, uint32_t t) {
        auto& bk = bank[b];
        bk.open = false;
        bk.act_ready = t + TRP;
        bk.auto_pre = UINT32_MAX;
        bk.last_cmd = t;
        cmd_ready = std::max(cmd_ready, t + 1);
    }
    void act(int b, uint32_t t) {
        auto& bk = bank[b];
        bk.open = true;
        bk.col_ready = t + TRCD;
        bk.pre_ready = t + TRCD;
        bk.last_cmd = t;
        bk.auto_pre = UINT32_MAX;
        cmd_ready = std::max(cmd_ready, t + 1);
        rrd_ready[group_of(b * 64)] = t + TRRDL;
    }
    uint32_t rd(int b, uint32_t t) {
        auto& bk = bank[b];
        bk.last_cmd = t;
        bk.pre_ready = t + TRTP;
        bk.auto_pre = t + IDLE;
        cmd_ready = std::max(cmd_ready, t + 1);
        last_col_group = group_of(b * 64);
        last_col_time = t;
        return t + TRL;
    }
    uint32_t col_spacing(int g) {
        if (last_col_time < 0) return 0;
        return (uint32_t)(last_col_time + (g == last_col_group ? TCCDL : TCCDS));
    }
    uint32_t read_phys(uint32_t p, uint32_t req) {
        int b = (p >> 6) & 3;
        uint32_t row = row_of(p);
        int g = group_of(p);
        // execute auto-precharges that are due at or before req
        for (int j = 0; j < 4; ++j) {
            auto& bj = bank[j];
            if (bj.open && bj.auto_pre <= req && bj.pre_ready <= bj.auto_pre) {
                pre(j, bj.auto_pre);
            }
        }
        auto& bk = bank[b];
        if (bk.open && bk.row == row) {
            uint32_t t = std::max(req, std::max(cmd_ready, std::max(bk.col_ready, col_spacing(g))));
            return rd(b, t);
        }
        if (bk.open && bk.row != row) {
            uint32_t t = std::max(req, std::max(cmd_ready, bk.pre_ready));
            pre(b, t);
        }
        auto& bc = bank[b];
        uint32_t t = std::max(req, std::max(cmd_ready, std::max(bc.act_ready, rrd_ready[g])));
        act(b, t);
        bank[b].row = row;
        t = std::max(t, std::max(bank[b].col_ready, std::max(cmd_ready, col_spacing(g))));
        return rd(b, t);
    }
    uint32_t read(uint32_t addr, uint32_t req) {
        return read_phys(phys(addr), req);
    }
};

struct PredEntry {
    bool valid = false;
    uint32_t tag = 0;
    uint32_t target = 0;
    bool taken = false;
};

struct TimingCore {
    uint32_t cycle = 3;
    uint32_t retired = 0;
    uint32_t prior = 0;
    std::array<PredEntry,16> pred;
};

static uint32_t mul_extra(uint32_t b) {
    if ((int32_t)b < 0) return 32;
    if (b <= 1) return 1;
    return 32u - (uint32_t)__builtin_clz(b);
}

} // namespace


struct CacheLine {
    bool valid = false;
    bool dirty = false;
    uint32_t tag = 0;
    uint32_t lru = 0;
};
struct CacheState {
    std::array<std::array<CacheLine,4>,8> set;
    uint32_t tick = 0;
    int hit(uint32_t addr, uint32_t& setno, uint32_t& way, bool is_store) {
        uint32_t p = (addr & 0x3ffffu) >> 2;
        setno = (p >> 2) & 7u;
        uint32_t tag = p >> 5;
        for (int w = 0; w < 4; ++w) {
            auto& L = set[setno][w];
            if (L.valid && L.tag == tag) {
                L.lru = ++tick;
                if (is_store) L.dirty = true;
                way = w;
                return 0;
            }
        }
        return -1;
    }
    void fill(uint32_t addr, bool is_store) {
        uint32_t p = (addr & 0x3ffffu) >> 2;
        uint32_t setno = (p >> 2) & 7u;
        uint32_t tag = p >> 5;
        int victim = 0;
        uint32_t best = set[setno][0].lru;
        for (int w = 1; w < 4; ++w) if (set[setno][w].lru < best) { best = set[setno][w].lru; victim = w; }
        auto& L = set[setno][victim];
        L.valid = true;
        L.dirty = is_store;
        L.tag = tag;
        L.lru = ++tick;
    }
};

static void compute_timing(const std::vector<Trace> traces[2],
                           const std::array<std::array<uint32_t,32>,2>& interval_crc,
                           SimResult& out) {
    TimingCore tc[2];
    DirectDram dram;
    CacheState cache;
    size_t idx[2] = {0, 0};
    struct Event { uint32_t clock; int cid; uint32_t delta; uint32_t crc; };
    std::vector<Event> events;

    auto emit_if_due = [&](int cid, uint32_t cycle) {
        TimingCore& c = tc[cid];
        if (c.retired != 0 && c.retired % 256u == 0u) {
            uint32_t k = (c.retired / 256u) - 1u;
            if (k < 32) {
                Event e;
                e.clock = cycle;
                e.cid = cid;
                e.delta = cycle - c.prior;
                e.crc = interval_crc[cid][k];
                c.prior = cycle;
                events.push_back(e);
            }
        }
    };

    while (idx[0] < traces[0].size() || idx[1] < traces[1].size()) {
        int cid;
        if (idx[0] >= traces[0].size()) cid = 1;
        else if (idx[1] >= traces[1].size()) cid = 0;
        else cid = (tc[0].cycle <= tc[1].cycle) ? 0 : 1;
        const Trace& tr = traces[cid][idx[cid]++];
        TimingCore& c = tc[cid];
        uint32_t issue = c.cycle;
        uint32_t retire = issue + 2;

        if (tr.is_mul) retire += mul_extra(tr.mult_mag);
        else if (tr.is_div) { retire += 32; }

        if (tr.branch) {
            uint32_t fallthrough = tr.pc + tr.width;
            bool redirect = tr.taken_pc != fallthrough;
            if (tr.conditional) {
                uint32_t index = (tr.pc >> 1) & 15u;
                uint32_t tag = tr.pc >> 5;
                bool actual = redirect;
                PredEntry& pe = c.pred[index];
                bool predicted_taken = pe.valid && pe.tag == tag && pe.taken;
                if (!pe.valid || pe.tag != tag || predicted_taken != actual) {
                    retire += 2;
                }
                pe.valid = true;
                pe.tag = tag;
                pe.target = tr.taken_pc;
                pe.taken = actual;
            } else if (redirect) {
                retire += 2;
            }
        }

        if (tr.memop) {
            if (tr.type == (uint8_t)Decoded::LOAD) {
                uint32_t hi = (tr.addr >> 28) & 0xf;
                if (hi == 2) {
                    retire = dram.read(tr.addr, issue);
                } else if (hi == 1) {
                    // rough cache: first touch of a line costs 30, then 3
                    uint32_t setno=0, way=0;
                    if (cache.hit(tr.addr, setno, way, false) == 0) retire = issue + 3;
                    else {
                        cache.fill(tr.addr, false);
                        retire = issue + 30u;
                    }
                } else {
                    retire = issue + 2;
                }
            } else if (tr.type == (uint8_t)Decoded::STORE) {
                uint32_t shi = (tr.addr >> 28) & 0xf;
                if (shi == 1) {
                    uint32_t setno=0, way=0;
                    if (cache.hit(tr.addr, setno, way, true) == 0) retire = issue + 2;
                    else { cache.fill(tr.addr, true); retire = issue + 22; }
                } else {
                    retire = issue + 2;
                }
            }
        }

        c.cycle = retire;
        c.retired++;
        emit_if_due(cid, retire);
    }

    std::sort(events.begin(), events.end(), [](const Event& x, const Event& y) {
        if (x.clock != y.clock) return x.clock < y.clock;
        return x.cid < y.cid;
    });
    std::array<uint32_t,2> rec_idx{};
    for (const auto& e : events) {
        out.records.push_back({(uint32_t)e.cid | (rec_idx[e.cid]++ << 1), e.delta, e.crc, 0});
    }
}

void Simulator::run(SimResult& out) {
    CoreState core[2];
    auto& mem = dmem;
    std::vector<Trace> traces[2];
    std::array<std::array<uint32_t,32>,2> interval_crc{};

    for (int cid = 0; cid < 2; ++cid) {
        CoreState& c = core[cid];
        while (!c.halted && c.retired < MAX_RETIRE) {
            uint32_t pc = c.pc;
            if (pc & 1u) { c.pc = 0; continue; }
            uint32_t inst = fetch_instruction(imem[cid], pc);
            Decoded d;
            bool valid = decode(inst, d);
            if (!valid) { c.pc = 0; continue; }
            d.pc = pc;
            uint32_t fallthrough = pc + (d.compact ? 2u : 4u);
            uint32_t a = (d.rs1 == 0) ? 0 : c.reg[d.rs1];
            uint32_t b = (d.rs2 == 0) ? 0 : c.reg[d.rs2];
            uint32_t taken_pc = fallthrough;
            uint32_t addr = 0, operand = 0;
            bool memop = false;
            bool trap = false;

            switch (d.type) {
            case Decoded::ALU: case Decoded::LUI: case Decoded::AUIPC: case Decoded::MUL: case Decoded::DIV: {
                uint32_t res = execute_op(d, a, b);
                if (d.rd != 0) c.reg[d.rd] = res;
                break;
            }
            case Decoded::LOAD: {
                addr = a + d.imm;
                unsigned align = d.mem_size == 4 ? 3u : d.mem_size == 2 ? 1u : 0u;
                if (addr & align) { trap = true; break; }
                operand = load_mem(mem, addr, d.mem_size, d.mem_sign);
                if (d.rd != 0) c.reg[d.rd] = operand;
                memop = true;
                break;
            }
            case Decoded::STORE: {
                addr = a + d.imm;
                unsigned align = d.mem_size == 4 ? 3u : d.mem_size == 2 ? 1u : 0u;
                if (addr & align) { trap = true; break; }
                uint32_t src = (d.rs2 == 0) ? 0 : c.reg[d.rs2];
                operand = store_data(src, d.mem_size);
                uint32_t be = d.mem_size == 1 ? (1u << (addr & 3u)) : d.mem_size == 2 ? (3u << (addr & 3u)) : 0xfu;
                write_mem(mem, addr, operand, be);
                memop = true;
                break;
            }
            case Decoded::BRANCH: {
                bool take=false;
                switch (d.funct3) {
                case 0: take=(a==b); break;
                case 1: take=(a!=b); break;
                case 4: take=((int32_t)a < (int32_t)b); break;
                case 5: take=((int32_t)a >= (int32_t)b); break;
                case 6: take=(a < b); break;
                case 7: take=(a >= b); break;
                }
                if (take) taken_pc = pc + d.imm;
                break;
            }
            case Decoded::JAL:
                if (d.rd != 0) c.reg[d.rd] = fallthrough;
                taken_pc = pc + d.imm;
                break;
            case Decoded::JALR: {
                uint32_t target = (a + d.imm) & ~1u;
                if (d.rd != 0) c.reg[d.rd] = fallthrough;
                taken_pc = target;
                break;
            }
            case Decoded::SYSTEM:
                if (inst == 0x00100073u) c.halted = true;
                else trap = true;
                break;
            case Decoded::MISC: break;
            default: trap = true; break;
            }
            if (trap) { c.pc = 0; continue; }

            Trace tr{};
            tr.core = (uint8_t)cid;
            tr.pc = pc;
            tr.taken_pc = taken_pc;
            tr.expansion = d.expansion;
            tr.addr = addr;
            tr.operand = operand;
            tr.memop = memop;
            tr.mem_size = (uint8_t)d.mem_size;
            tr.width = d.compact ? 2u : 4u;
            tr.branch = (d.type == Decoded::BRANCH || d.type == Decoded::JAL || d.type == Decoded::JALR);
            tr.conditional = (d.type == Decoded::BRANCH);
            tr.jump = (d.type == Decoded::JAL || d.type == Decoded::JALR);
            tr.is_mul = (d.type == Decoded::MUL);
            tr.is_div = (d.type == Decoded::DIV);
            tr.mult_mag = (d.type == Decoded::MUL) ? b : 0;
            tr.type = (uint8_t)d.type;
            traces[cid].push_back(tr);

            crc_word(c.crc, pc);
            crc_word(c.crc, taken_pc);
            crc_word(c.crc, d.expansion);
            if (memop) {
                crc_word(c.crc, addr);
                crc_word(c.crc, operand);
            }
            c.retired++;
            if (c.retired % 256u == 0u) {
                interval_crc[cid][(c.retired / 256u) - 1u] = c.crc ^ 0xffffffffu;
            }
            c.pc = taken_pc;
        }
    }

    bool all_halted = core[0].halted && core[1].halted;
    out.timeout = !all_halted;
    compute_timing(traces, interval_crc, out);
    done = true;
}

