#include "device_vp.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>
#include <queue>
#include <unordered_map>

namespace {
using Word = uint32_t;
using u64 = uint64_t;

constexpr Word crc_poly = 0xEDB88320u;
std::array<Word, 256> make_crc_table() {
    std::array<Word, 256> t{};
    for (Word i = 0; i < 256; ++i) {
        Word c = i;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ ((c & 1) ? crc_poly : 0);
        t[i] = c;
    }
    return t;
}
const auto crc_table = make_crc_table();
Word crc_update(Word crc, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        crc = crc_table[(crc ^ p[i]) & 0xff] ^ (crc >> 8);
    }
    return crc;
}
Word crc_bytes(const std::vector<uint8_t>& v) {
    Word c = 0xffffffffu;
    c = crc_update(c, v.data(), v.size());
    return c ^ 0xffffffffu;
}

Word sext12(Word x) { return (x & 0x800) ? (x | 0xfffff000u) : x; }
unsigned bitlen32(Word x) {
    unsigned n = 0;
    while (x) { ++n; x >>= 1; }
    return n;
}

struct Decoded {
    Word op = 0;
    Word d = 0, a = 0, b = 0, imm = 0;
    Word raw = 0;
};

Decoded decode(Word w) {
    Decoded x;
    x.raw = w;
    x.op = w >> 26;
    x.d = (w >> 22) & 15;
    x.a = (w >> 18) & 15;
    x.b = (w >> 14) & 15;
    x.imm = w & 0xfff;
    if (x.op >= 0x10 && x.op <= 0x14) {
        // For LUI d/u; STW/STH b/a/i; FENCE; SCW d/a/b/i handled per op below.
    }
    return x;
}

struct Checkpoint {
    Word core, idx, dt, digest;
};

struct CoreState {
    int id;
    std::array<Word, 16> r{};
    Word pc = 0;
    Word next_pc = 0;
    Word retired = 0;
    u64 retire_at = 0;
    u64 last_boundary = 0;
    Word checkpoint_idx = 0;
    bool done = false;

    // dependency/timing bookkeeping
    Word last_dest = 32;
    bool last_was_load = false;
    bool last_was_twostage = false;
    Word reservation_line = 0xffffffffu;
    bool reservation_valid = false;
    int since_mem = 1000;
    bool prev_mem_l2miss = false;
    int sb_count = 0;
    bool sb_warm = false;
    int last_load_line = -1;
    int last_stride = 0;
    int prefetch_state = 0;
};

struct L1Line {
    bool valid = false;
    bool dirty = false;
    Word tag = 0;
    uint8_t data[16] = {};
};

struct L2Line {
    bool valid = false;
    bool dirty = false;
    Word tag = 0;
    uint8_t data[16] = {};
};

struct Divider {
    // global shared unsigned divider
    bool busy = false;
    int owner = -1;
    int service_left = 0;
    int cursor = 0;
    std::array<u64, 3> latch_ready{}; // cycle at which each core may submit
    std::array<bool, 3> waiting{};
};

struct MemoryModel {
    std::array<uint8_t, 65536> mem{};
    // Private L1 caches
    std::array<std::array<L1Line, 4>, 3 * 16> l1{}; // core*16sets *4ways

    // Inclusive L2: 64 sets x 4 ways
    std::array<std::array<L2Line, 4>, 64> l2{};

    u64 mem_busy_until = 0;

    // Store buffers (one per core), simple FIFO of pending stores.
    struct Store {
        Word addr;
        Word value;
        uint8_t mask; // 0xf word, 0x3 half
        bool half;
    };
    std::array<std::vector<Store>, 3> sb;

    int l1_set(int core, Word addr) const { return core * 16 + ((addr >> 4) & 15); }
    Word l1_tag(Word addr) const { return (addr >> 8) & 0xff; }
    int l2_set(Word addr) const { return (addr >> 4) & 63; }
    Word l2_tag(Word addr) const { return (addr >> 10) & 0x3f; }

    int find_l1(int core, Word addr) const {
        int set = l1_set(core, addr);
        Word tag = l1_tag(addr);
        for (int i = 0; i < 4; ++i)
            if (l1[set][i].valid && l1[set][i].tag == tag) return i;
        return -1;
    }
    int find_l2(Word addr) const {
        int set = l2_set(addr);
        Word tag = l2_tag(addr);
        for (int i = 0; i < 4; ++i)
            if (l2[set][i].valid && l2[set][i].tag == tag) return i;
        return -1;
    }
    void fill_l1(int core, Word addr, const uint8_t* data) {
        int set = l1_set(core, addr);
        Word tag = l1_tag(addr);
        int way = 0;
        for (int i = 0; i < 4; ++i) if (!l1[set][i].valid) { way = i; break; }
        if (l1[set][way].valid && l1[set][way].dirty) {
            // writeback dirty victim (simplified: copy to L2/mem immediately)
            Word victim_addr = (l1[set][way].tag << 8) | ((addr & 0xf0) & 0xff);
            std::memcpy(&mem[victim_addr & 0xfffc], l1[set][way].data, 16);
        }
        auto& line = l1[set][way];
        line.valid = true;
        line.dirty = false;
        line.tag = tag;
        std::memcpy(line.data, data, 16);
    }
    void fill_l2(Word addr, const uint8_t* data) {
        int set = l2_set(addr);
        Word tag = l2_tag(addr);
        int way = 0;
        for (int i = 0; i < 4; ++i) if (!l2[set][i].valid) { way = i; break; }
        if (l2[set][way].valid && l2[set][way].dirty) {
            Word victim_addr = ((l2[set][way].tag & 0x3f) << 10) | ((addr & 0x3f0) & 0x3ff);
            std::memcpy(&mem[victim_addr & 0xfffc], l2[set][way].data, 16);
        }
        auto& line = l2[set][way];
        line.valid = true;
        line.dirty = false;
        line.tag = tag;
        std::memcpy(line.data, data, 16);
    }
};

Word reg_read(const CoreState& c, Word r) {
    if (r == 0) return 0;
    if (r == 15) return c.id;
    return c.r[r];
}

void reg_write(CoreState& c, Word r, Word v) {
    if (r == 0 || r == 15) return;
    c.r[r] = v;
}

} // namespace

struct DeviceVp::Impl {
    std::array<std::vector<Word>, 3> text;
    std::array<Word, 3> text_len{};
    std::array<uint8_t, 65536> initial_mem{};
    Word ops = 0;
    Word cap = 300000;
    Word status = 0;
    Word mem_crc = 0;
    std::array<Word, 3> totals{};
    std::vector<Checkpoint> records;
    bool simulated = false;
    MemoryModel mm;

    Impl() {
        for (auto& t : text) t.resize(1024);
    }

    void reset_run() {
        mm = MemoryModel{};
        std::memcpy(mm.mem.data(), initial_mem.data(), initial_mem.size());
        records.clear();
        totals.fill(0);
        status = 0;
        simulated = true;
    }

    void simulate();
};

Word exec_alu(Word op, Word x, Word y) {
    switch (op) {
        case 0x00: return x + y;
        case 0x01: return x - y;
        case 0x02: return x & y;
        case 0x03: return x | y;
        case 0x04: return x ^ y;
        case 0x05: return (int32_t)x < (int32_t)y ? 1 : 0;
        case 0x06: return (x << 2) + y;
        case 0x07: {
            Word r = (x >> 7) | (x << (32 - 7));
            return r ^ y;
        }
        case 0x08: return (x & 0xffff) * (y & 0xffff);
        case 0x09: return x >> (y & 31);
        case 0x0a: return y == 0 ? 0xffffffffu : x / y;
        case 0x0b: return y == 0 ? x : x % y;
        default: return 0;
    }
}

unsigned divider_service(Word x, Word y) {
    if (x == 0 || y == 0) return 3;
    int bl = int(bitlen32(x)) - int(bitlen32(y)) + 1;
    if (bl < 0) bl = 0;
    return 3u + unsigned((bl + 1) / 2);
}

void DeviceVp::Impl::simulate() {
    reset_run();

    std::array<CoreState, 3> cores{};
    for (int c = 0; c < 3; ++c) {
        cores[c].id = c;
        cores[c].retire_at = 4;
    }

    u64 divider_free = 0;
    int divider_cursor = 1;

    std::array<std::unordered_map<Word, bool>, 3> seen_jump;
    std::array<std::unordered_map<Word, bool>, 3> seen_cond;
    std::array<bool, 3> seen_ret{};

    u64 max_tick = 300000;
    while (true) {
        bool any = false;
        for (const auto& c : cores) if (!c.done) any = true;
        if (!any) break;

        u64 t = UINT64_MAX;
        for (auto& c : cores) if (!c.done) t = std::min(t, c.retire_at);
        if (t >= max_tick) { status = (2u << 16) | Word(records.size()); break; }

        int chosen = -1;
        bool any_div_ready = false;
        for (int cc = 0; cc < 3; ++cc) {
            if (cores[cc].done || cores[cc].retire_at != t) continue;
            if (chosen < 0) chosen = cc;
            if (cores[cc].pc < text_len[cc]) {
                Word op = text[cc][cores[cc].pc] >> 26;
                if (op == 0x0a || op == 0x0b) any_div_ready = true;
            }
        }
        if (any_div_ready) {
            for (int k = 0; k < 3; ++k) {
                int cc = (divider_cursor + k) % 3;
                if (cores[cc].done || cores[cc].retire_at != t) continue;
                if (cores[cc].pc < text_len[cc]) {
                    Word op = text[cc][cores[cc].pc] >> 26;
                    if (op == 0x0a || op == 0x0b) { chosen = cc; break; }
                }
            }
        }
        if (any_div_ready) divider_cursor = (chosen + 1) % 3;
        CoreState& c = cores[chosen];
        {
            if (c.pc >= text_len[c.id]) {
                // execution error; mark timeout-like but harness won't see a clean status.
                status = 0;
                return;
            }
            Word instr_word = text[c.id][c.pc];
            Decoded x = decode(instr_word);
            Word xv = 0, yv = 0;
            if (x.op <= 0x0b) {
                xv = reg_read(c, x.a);
                yv = reg_read(c, x.b);
            } else if (x.op == 0x0c) {
                xv = reg_read(c, x.a);
            } else if (x.op >= 0x0d && x.op <= 0x0f) {
                xv = reg_read(c, x.a);
            } else if (x.op == 0x10) {
                // no operands
            } else if (x.op == 0x11 || x.op == 0x12) {
                xv = reg_read(c, x.a);
                yv = reg_read(c, x.d);
            } else if (x.op == 0x13) {
            } else if (x.op == 0x14) {
                xv = reg_read(c, x.a);
                yv = reg_read(c, x.b);
            } else if (x.op >= 0x15 && x.op <= 0x17) {
                xv = reg_read(c, x.d);
                yv = reg_read(c, x.a);
            } else if (x.op == 0x18 || x.op == 0x19 || x.op == 0x1a) {
            }

            bool is_load = (x.op == 0x0d || x.op == 0x0e || x.op == 0x0f);
            bool is_store = (x.op == 0x11 || x.op == 0x12);
            bool is_div = (x.op == 0x0a || x.op == 0x0b);
            bool is_twostage = (x.op == 0x06 || x.op == 0x07 || x.op == 0x08 || x.op == 0x09);
            bool is_control = x.op >= 0x15 && x.op <= 0x1a;
            bool taken = false;
            Word branch_target = c.next_pc + 1;
            Word mem_addr = 0;

            switch (x.op) {
                case 0x00: case 0x01: case 0x02: case 0x03: case 0x04:
                case 0x05: case 0x06: case 0x07: case 0x08: case 0x09:
                    reg_write(c, x.d, exec_alu(x.op, xv, yv));
                    break;
                case 0x0a: case 0x0b: {
                    reg_write(c, x.d, exec_alu(x.op, xv, yv));
                    break;
                }
                case 0x0c:
                    reg_write(c, x.d, xv + sext12(x.imm));
                    break;
                case 0x0d: case 0x0e: case 0x0f: {
                    Word ea = (xv + sext12(x.imm)) & 0xffff;
                    mem_addr = ea & 0xffff;
                    uint32_t val = 0;
                    for (int j = 0; j < 4; ++j) val |= Word(mm.mem[(ea & 0xfffc) + j]) << (8 * j);
                    if (x.op == 0x0e) val &= 0xffff;
                    reg_write(c, x.d, val);
                    if (x.op == 0x0f) {
                        c.reservation_valid = true;
                        c.reservation_line = mem_addr >> 4;
                    }
                    break;
                }
                case 0x10:
                    reg_write(c, x.d, (instr_word & 0xffffu) << 16);
                    break;
                case 0x11: case 0x12: {
                    Word ea = (xv + sext12(x.imm)) & 0xffff;
                    mem_addr = ea & 0xffff;
                    if (x.op == 0x11) {
                        for (int j = 0; j < 4; ++j) mm.mem[(ea & 0xfffc) + j] = uint8_t(yv >> (8 * j));
                    } else {
                        mm.mem[ea & 0xfffe] = uint8_t(yv);
                        mm.mem[(ea & 0xfffe) + 1] = uint8_t(yv >> 8);
                    }
                    for (int oc = 0; oc < 3; ++oc) {
                        if (oc != c.id && cores[oc].reservation_valid &&
                            cores[oc].reservation_line == (mem_addr >> 4)) {
                            cores[oc].reservation_valid = false;
                        }
                    }
                    break;
                }
                case 0x13:
                    break;
                case 0x14: {
                    Word ea = (xv + sext12(x.imm)) & 0xffff;
                    mem_addr = ea & 0xffff;
                    bool ok = c.reservation_valid && (c.reservation_line == (mem_addr >> 4));
                    if (ok) {
                        for (int j = 0; j < 4; ++j) mm.mem[(ea & 0xfffc) + j] = uint8_t(yv >> (8 * j));
                        c.reservation_valid = false;
                        for (int oc = 0; oc < 3; ++oc) {
                            if (oc != c.id && cores[oc].reservation_valid &&
                                cores[oc].reservation_line == (mem_addr >> 4)) {
                                cores[oc].reservation_valid = false;
                            }
                        }
                    }
                    reg_write(c, x.d, ok ? 0 : 1);
                    break;
                }
                case 0x15: case 0x16: case 0x17: {
                    bool cond = x.op == 0x15 ? xv == yv : x.op == 0x16 ? xv != yv : xv < yv;
                    taken = cond;
                    branch_target = x.imm & 0x3ff;
                    break;
                }
                case 0x18:
                    taken = true;
                    branch_target = x.imm & 0x3ff;
                    break;
                case 0x19:
                    taken = true;
                    branch_target = x.imm & 0x3ff;
                    reg_write(c, 14, (c.pc + 1) & 0x3ff);
                    break;
                case 0x1a:
                    taken = true;
                    branch_target = reg_read(c, 14) & 0x3ff;
                    break;
                default:
                    break;
            }

            Word next_pc = c.pc + 1;
            if (taken) next_pc = branch_target;

            // Advance timing.
            u64 add = 1;
            if (is_load) add = 3;
            if (is_store) {
                if (c.sb_count < 6) {
                    add = 3;
                    c.sb_count++;
                } else {
                    add = 3 + (c.sb_warm ? 18 : 7);
                    c.sb_count = 3;
                    c.sb_warm = true;
                }
            }
            if (is_div) {
                unsigned S = divider_service(xv, yv);
                u64 start = std::max<u64>(t + 1, divider_free);
                add = start + S - t;
                divider_free = start + S;
            }

            // dependency stall for load/two-stage results
            bool dep_use = false;
            if (x.a == c.last_dest || x.b == c.last_dest) {
                if (c.last_was_load || c.last_was_twostage) dep_use = true;
            }
            if (dep_use) add += 1;
            if (c.retired > 0 && is_twostage && (x.d == x.a || x.d == x.b) && !dep_use) add += 1;

            if (is_control) {
                if (x.op == 0x18 || x.op == 0x19) {
                    if (!seen_jump[c.id][c.pc]) { seen_jump[c.id][c.pc] = true; add += 2; }
                } else if (x.op >= 0x15 && x.op <= 0x17) {
                    if (!seen_cond[c.id][c.pc]) {
                        seen_cond[c.id][c.pc] = true;
                        if (taken) add += 14;
                    }
                } else if (x.op == 0x1a) {
                    if (!seen_ret[c.id]) { seen_ret[c.id] = true; add += 2; }
                }
            }

            // Memory timing: private L1, shared L2 and memory controller.
            int l1h = -1, l2h = -1;
            bool stride_prefetch_hit = false;
            if (is_load) {
                l1h = mm.find_l1(c.id, mem_addr);
                if (l1h < 0) l2h = mm.find_l2(mem_addr);
                int since = c.since_mem;
                int pen = 0;
                if (since < 4) pen = 4 - since;
                if (l1h >= 0) {
                    add = 3 + (c.prev_mem_l2miss ? 1 : 0);
                } else if (l2h >= 0) {
                    unsigned service = (mm.mem_busy_until > t + 1) ? 4u : 11u + unsigned(pen);
                    u64 start = std::max<u64>(t + 1, mm.mem_busy_until);
                    add = start + service - t;
                    mm.mem_busy_until = start + service;
                } else {
                    bool stride_override = false;
                    int line = int(mem_addr >> 4);
                    if (c.last_load_line >= 0) {
                        int st = line - c.last_load_line;
                        if (st != 0 && (st >= 4 || st <= -4)) {
                            stride_override = true;
                            if (c.last_stride == st) {
                                if (st >= -7 && st <= 7) {
                                    if (c.prefetch_state == 1) { add = 5; c.prefetch_state = 0; stride_prefetch_hit = true; }
                                    else { add = 25; c.prefetch_state = 1; }
                                } else {
                                    add = 25;
                                }
                            } else {
                                c.last_stride = st;
                                c.prefetch_state = (st >= -7 && st <= 7) ? 2 : 0;
                                add = 25;
                            }
                        } else {
                            c.last_stride = st;
                            c.prefetch_state = 0;
                        }
                    }
                    if (!stride_override) {
                        unsigned service = 25u + unsigned(pen);
                        u64 start = std::max<u64>(t + 1, mm.mem_busy_until);
                        add = start + service - t;
                        mm.mem_busy_until = start + service + 5;
                    } else {
                        mm.mem_busy_until = t + add;
                    }
                }
            }
            // fill caches after access
            if (is_load) {
                if (mm.find_l1(c.id, mem_addr) < 0) {
                    int now_l2h = mm.find_l2(mem_addr);
                    uint8_t line[16];
                    if (now_l2h >= 0) {
                        int set = mm.l2_set(mem_addr);
                        std::memcpy(line, mm.l2[set][now_l2h].data, 16);
                    } else {
                        Word base = mem_addr & 0xfff0;
                        std::memcpy(line, &mm.mem[base], 16);
                        mm.fill_l2(mem_addr, line);
                    }
                    mm.fill_l1(c.id, mem_addr, line);
                }
            }
            if (is_store) {
                int l1h = mm.find_l1(c.id, mem_addr);
                if (l1h >= 0) {
                    auto& line = mm.l1[mm.l1_set(c.id, mem_addr)][l1h];
                    line.dirty = true;
                } else {
                    int l2h = mm.find_l2(mem_addr);
                    uint8_t line[16];
                    if (l2h >= 0) {
                        int set = mm.l2_set(mem_addr);
                        std::memcpy(line, mm.l2[set][l2h].data, 16);
                    } else {
                        Word base = mem_addr & 0xfff0;
                        std::memcpy(line, &mm.mem[base], 16);
                        mm.fill_l2(mem_addr, line);
                    }
                    mm.fill_l1(c.id, mem_addr, line);
                    auto& l1line = mm.l1[mm.l1_set(c.id, mem_addr)][mm.find_l1(c.id, mem_addr)];
                    l1line.dirty = true;
                }
                // Update memory immediately for now (no store-buffer drain timing).
            }

            // Update architectural PC and state.
            u64 next_retire = t + add;
            if (is_load) c.last_load_line = int(mem_addr >> 4);
            c.prev_mem_l2miss = (is_load && l1h < 0 && l2h < 0 && !stride_prefetch_hit);
            if (is_load || is_store) c.since_mem = 0;
            else c.since_mem++;
            c.last_dest = x.d;
            c.last_was_load = is_load;
            c.last_was_twostage = is_twostage;
            c.pc = next_pc;
            c.next_pc = next_pc;
            c.retire_at = next_retire;
            ++c.retired;

            if (c.retired == ops) {
                c.done = true;
            }

            if (c.retired % 128 == 0) {
                Word dt = Word(next_retire - c.last_boundary);
                c.last_boundary = next_retire;
                Word digest = 0xffffffffu;
                for (int r = 1; r <= 14; ++r) {
                    uint8_t b[4];
                    Word v = c.r[r];
                    for (int j = 0; j < 4; ++j) b[j] = uint8_t(v >> (8 * j));
                    digest = crc_update(digest, b, 4);
                }
                uint8_t pcb[4];
                Word next10 = next_pc & 0x3ff;
                for (int j = 0; j < 4; ++j) pcb[j] = uint8_t(next10 >> (8 * j));
                digest = crc_update(digest, pcb, 4);
                digest ^= 0xffffffffu;
                records.push_back({Word(c.id), c.checkpoint_idx, dt, digest});
                totals[c.id] += dt;
                ++c.checkpoint_idx;
            }
        }
    }

    if (status != 2) {
        // drain stores and dirty lines into memory (direct writes already applied)
        std::sort(records.begin(), records.end(), [](const Checkpoint& a, const Checkpoint& b) {
            return a.core != b.core ? a.core < b.core : a.idx < b.idx;
        });
        mem_crc = crc_bytes(std::vector<uint8_t>(mm.mem.begin(), mm.mem.end()));
        status = (1u << 16) | Word(records.size());
    }
}
DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name), p_(new Impl) {
    socket.register_b_transport(this, &DeviceVp::transport);
}

DeviceVp::~DeviceVp() = default;

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    Word addr = Word(tx.get_address());
    Word value = 0;
    unsigned char* data = tx.get_data_ptr();
    for (int j = 0; j < 4; ++j) value |= Word(data[j]) << (8 * j);
    bool write = tx.get_command() == tlm::TLM_WRITE_COMMAND;

    if (addr < 0x03000) {
        if (write) {
            unsigned c = addr / 0x1000;
            unsigned i = (addr % 0x1000) / 4;
            if (c < 3 && i < 1024) {
                p_->text[c][i] = value;
                p_->text_len[c] = std::max<Word>(p_->text_len[c], i + 1);
            }
        }
    } else if (addr >= 0x10000 && addr < 0x20000) {
        if (write) {
            Word a = addr - 0x10000;
            if (a <= 0xfffc) {
                p_->initial_mem[a] = uint8_t(value);
                p_->initial_mem[a + 1] = uint8_t(value >> 8);
                p_->initial_mem[a + 2] = uint8_t(value >> 16);
                p_->initial_mem[a + 3] = uint8_t(value >> 24);
            }
        }
    } else if (addr >= 0x20000 && addr < 0x20020) {
        if (write) {
            if (addr == 0x20000) {
                p_->ops = value & 0xffff;
            } else if (addr == 0x20004) {
                if (value & 1) {
                    p_->reset_run();
                    p_->simulate();
                    bool timed_out = ((p_->status >> 16) & 0x3) == 2;
                    Word elapsed = timed_out ? p_->cap : std::max({p_->totals[0], p_->totals[1], p_->totals[2]});
                    delay = sc_core::sc_time(elapsed * 10, sc_core::SC_NS);
                }
            } else if (addr == 0x2000c) {
                p_->cap = value;
            }
        } else {
            if (addr == 0x20008) value = p_->status;
            else if (addr == 0x2000c) value = p_->cap;
            else if (addr == 0x20010) value = p_->totals[0];
            else if (addr == 0x20014) value = p_->totals[1];
            else if (addr == 0x20018) value = p_->totals[2];
            else if (addr == 0x2001c) value = p_->mem_crc;
        }
    } else if (addr >= 0x30000 && addr < 0x30600) {
        unsigned i = (addr - 0x30000) / 16;
        if (!write && i < p_->records.size()) {
            unsigned off = addr & 15;
            if (off == 0) value = p_->records[i].core;
            else if (off == 4) value = p_->records[i].idx;
            else if (off == 8) value = p_->records[i].dt;
            else value = p_->records[i].digest;
        }
    }

    for (int j = 0; j < 4; ++j) data[j] = uint8_t(value >> (8 * j));
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
