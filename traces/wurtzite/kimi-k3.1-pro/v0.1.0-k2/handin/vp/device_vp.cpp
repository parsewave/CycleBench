#include "device_vp.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstring>
#include <deque>
#include <limits>
#include <tuple>
#include <vector>

namespace {
using Word = std::uint32_t;
using U64 = std::uint64_t;
using S64 = std::int64_t;
constexpr int limit = 200000;

Word crc_byte(Word crc, unsigned value) {
    crc ^= value & 255;
    for (int i = 0; i < 8; ++i) crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    return crc;
}
void crc_word(Word& crc, Word value) {
    for (int i = 0; i < 4; ++i) crc = crc_byte(crc, value >> (8 * i));
}
Word sext(Word value, unsigned bits) {
    Word sign = 1u << (bits - 1);
    return (value ^ sign) - sign;
}
int bit_length(Word value) {
    int n = 0;
    do { ++n; value >>= 1; } while (value);
    return n;
}

struct Record {
    int core = 0;
    int index = 0;
    int time = 0;
    Word delta = 0;
    Word crc = 0;
};
struct Store {
    Word p = 0;
    Word data = 0;
    unsigned mask = 0;
    bool cached = false;
    bool valid = false;
};
struct Line {
    bool valid = false;
    bool dirty = false;
    Word tag = 0;
    std::array<Word, 4> data{};
};
struct Bank {
    bool open = false;
    Word row = 0;
    int pre_start = -1;
    int pre_end = -1;
};
struct WriteTxn {
    Store store;
    int source = 0;
    int admitted = 0;
};

struct Core {
    std::array<unsigned char, 16384> image{};
    std::array<Word, 32> reg{};
    Word pc = 0;
    Word crc = 0xffffffffu;
    int retired = 0;
    int checkpoint = 0;
    int previous_checkpoint = 0;
    int next = 3;
    bool halted = false;
    bool load_pending = false;
    bool load_cached = false;
    int load_time = 0;
    Word load_value = 0;
    unsigned load_rd = 0;
    unsigned load_funct3 = 0;
    Word load_ea = 0;
    Word load_pc = 0;
    Word load_next = 0;
    Word load_inst = 0;
    std::deque<Store> stores;
    int direct_burst_count = 0;
    int direct_burst_start = 0;
    struct Predict { bool valid = false; bool taken = false; Word pc = 0; Word target = 0; };
    std::array<Predict, 16> predict{};
};

struct CachePort {
    bool pending = false;
    bool load = false;
    int ready = 0;
    int extra_delay = 0;
    int core = 0;
    Word p = 0;
    unsigned mask = 0;
    Word data = 0;
    unsigned rd = 0;
    unsigned funct3 = 0;
    Word ea = 0;
    Word pc = 0;
    Word next = 0;
    Word inst = 0;
    bool victim_dirty = false;
    Word victim_p = 0;
    int share = -1;
};
}

struct DeviceVP::Impl {
    std::array<Core, 2> core;
    std::vector<Word> memory = std::vector<Word>(131072, 0);
    std::array<std::array<Line, 4>, 8> cache{};
    std::array<unsigned, 8> lru{};
    std::array<Bank, 4> bank{};
    std::array<CachePort, 2> port{};
    bool refill_busy = false;
    bool first_cached_store = true;
    int refill_turn = 0;
    std::deque<WriteTxn> writes;
    std::vector<Record> records;
    bool started = false;
    bool done = false;
    bool timeout = false;
    int cycle = 0;
    int next_write = 0;
    std::array<int, 4> bank_write_ready{{0, 0, 0, 0}};
    int last_write_bank = -1;
    int last_write_cycle = -100;
    int admission = 0;
    std::array<int, 3> last_read_bank{{-1, -1, -1}};
    std::array<int, 3> prior_read_bank{{-1, -1, -1}};
    std::array<int, 3> read_turns{{0, 0, 0}};
    std::array<int, 2> prior_store_bank{{-1, -1}};
    std::array<int, 2> last_store_bank{{-1, -1}};
    std::array<int, 2> store_turns{{0, 0}};
    std::array<Store, 2> last_direct_store{};
    std::array<int, 2> last_direct_store_time{{-100, -100}};
    int refresh_at = 128;
    int refresh_debt = 0;
    int refresh_pending = 0;
    int idle_run = 0;
    bool refresh_warm = false;
    bool refresh_traffic = false;
    bool refresh_direct = false;
    Word last_traffic_p = 0xffffffffu;
    std::array<bool, 4> activated{{false, false, false, false}};
    int power_start = -1;
    bool power_down = false;

    void reset() {
        core = {};
        memory.assign(131072, 0);
        cache = {};
        lru = {};
        bank = {};
        port = {};
        refill_busy = false;
        first_cached_store = true;
        refill_turn = 0;
        writes.clear();
        records.clear();
        started = done = timeout = false;
        cycle = 0;
        next_write = 0;
        bank_write_ready.fill(0);
        last_write_bank = -1;
        last_write_cycle = -100;
        admission = 0;
        last_read_bank.fill(-1);
        prior_read_bank.fill(-1);
        read_turns.fill(0);
        prior_store_bank.fill(-1);
        last_store_bank.fill(-1);
        store_turns.fill(0);
        last_direct_store = {};
        last_direct_store_time.fill(-100);
        refresh_at = 128;
        refresh_debt = 0;
        refresh_pending = 0;
        idle_run = 0;
        refresh_warm = false;
        refresh_traffic = false;
        refresh_direct = false;
        last_traffic_p = 0xffffffffu;
        activated.fill(false);
        power_start = -1;
        power_down = false;
    }

    static Word physical(Word ea, bool& valid, bool& cached) {
        unsigned high = ea >> 28;
        valid = high == 1 || high == 2;
        cached = high == 1;
        Word p = (ea >> 2) & 0xffff;
        return p | (high == 2 ? 0x10000u : 0);
    }

    Word read_word(Word p) const { return memory[p & 0x1ffff]; }
    void write_word(Word p, Word data, unsigned mask) {
        Word& old = memory[p & 0x1ffff];
        for (unsigned i = 0; i < 4; ++i) if (mask & (1u << i)) {
            old = (old & ~(0xffu << (8 * i))) | (data & (0xffu << (8 * i)));
        }
    }

    int memory_read(Word p, int request, bool burst, int source = 2) {
        unsigned b = (p >> 6) & 3;
        Word row = (p >> 8) & 0x1ff;
        Bank& state = bank[b];
        int turn_penalty = 0;
        if (last_read_bank[source] >= 0 && int(b) != last_read_bank[source]) {
            if (prior_read_bank[source] == last_read_bank[source] && read_turns[source]++ >= 1) turn_penalty = 2;
            prior_read_bank[source] = last_read_bank[source];
            last_read_bank[source] = b;
        } else if (last_read_bank[source] < 0) last_read_bank[source] = b;
        else { prior_read_bank[source] = last_read_bank[source]; }
        bool effectively_closed = !state.open || (state.pre_start >= 0 && request >= state.pre_start);
        int refresh_cost = refresh_direct && effectively_closed ? 12 : 16;
        int response = request + 6 + refresh_cost * refresh_debt + turn_penalty;
        refresh_debt = 0;
        if (power_down || (power_start >= 0 && request >= power_start)) {
            response += 6;
            power_down = false;
            for (Bank& b : bank) { b.open = false; b.pre_start = -1; b.pre_end = -1; }
        }
        if (state.pre_start >= 0 && request > state.pre_start && request < state.pre_end) {
            response += state.pre_end - request;
            state.open = false;
        } else if (state.pre_start >= 0 && request >= state.pre_end) {
            state.open = false;
        }
        bool activates = !state.open || state.row != row;
        if (activates) {
            if (activated[b] || burst) refresh_traffic = true;
            if (activated[b] && !burst) refresh_direct = true;
            activated[b] = true;
        }
        if (!state.open) response += 6;
        else if (state.row != row) response += 12;
        state.open = true;
        state.row = row;
        if (burst) {
            response += 16;
            state.pre_start = response + 3;
            state.pre_end = response + 9;
            power_start = response + 19;
        } else {
            state.pre_start = response + 7;
            state.pre_end = response + 13;
            power_start = response + 23;
        }
        return response;
    }

    void touch_lru(unsigned set, unsigned way) {
        unsigned bits = lru[set];
        if (way == 0) bits |= 1;
        else if (way == 1) bits = (bits & ~1u) | 2;
        else if (way == 2) bits = (bits & ~4u) | 1;
        else bits &= ~5u;
        lru[set] = bits & 7;
    }
    unsigned choose_way(unsigned set) {
        for (unsigned i = 0; i < 4; ++i) if (!cache[set][i].valid) return i;
        unsigned bits = lru[set];
        unsigned left = (bits & 1) ? 2 : 0;
        if (left == 0) return (bits & 2) ? 1 : 0;
        return (bits & 4) ? 3 : 2;
    }
    int find_line(Word p) {
        unsigned set = (p >> 2) & 7;
        Word tag = p >> 5;
        for (unsigned i = 0; i < 4; ++i) if (cache[set][i].valid && cache[set][i].tag == tag) return i;
        return -1;
    }
    Word cache_read(Word p) {
        int way = find_line(p);
        if (way >= 0) return cache[(p >> 2) & 7][way].data[p & 3];
        return read_word(p);
    }

    void retire(Core& c, Word pc, Word next, Word inst, bool memory_op = false,
                Word ea = 0, Word operand = 0, int time_offset = 0) {
        crc_word(c.crc, pc);
        crc_word(c.crc, next);
        crc_word(c.crc, inst);
        if (memory_op) {
            crc_word(c.crc, ea);
            crc_word(c.crc, operand);
        }
        ++c.retired;
        if ((c.retired & 255) == 0) {
            Record r;
            r.core = static_cast<int>(&c - &core[0]);
            r.index = c.checkpoint++;
            r.time = cycle + 2 + time_offset;
            r.delta = r.time - c.previous_checkpoint;
            r.crc = c.crc ^ 0xffffffffu;
            c.previous_checkpoint = r.time;
            records.push_back(r);
        }
        if (c.retired > 8192) timeout = true;
    }

    Word expand_compact(Word insn) {
        unsigned op = insn & 3;
        unsigned f3 = (insn >> 13) & 7;
        unsigned rd = (insn >> 7) & 31;
        unsigned rs2 = (insn >> 2) & 31;
        if (op == 1 && f3 == 0) {
            Word imm = sext(((insn >> 2) & 31) | ((insn >> 7) & 0x20), 6);
            return 0x13 | (imm << 20) | (rd << 15) | (rd << 7);
        }
        if (op == 1 && f3 == 2) {
            Word imm = sext(((insn >> 2) & 31) | ((insn >> 7) & 0x20), 6);
            return 0x13 | (imm << 20) | (rd << 7);
        }
        if (op == 2 && f3 == 4) {
            return 0x33 | (rs2 << 20) | (((insn >> 12) & 1) ? rd : 0) << 15 | (rd << 7);
        }
        if (op == 1 && f3 == 5) {
            Word d = ((insn >> 12) & 1) << 11 | ((insn >> 11) & 1) << 4 |
                ((insn >> 8) & 3) << 8 | ((insn >> 10) & 1) << 10 |
                ((insn >> 7) & 1) << 6 | ((insn >> 6) & 1) << 7 |
                ((insn >> 3) & 7) << 1 | ((insn >> 2) & 1) << 5;
            d = sext(d, 12);
            return ((d >> 20) & 1) << 31 | ((d >> 1) & 0x3ff) << 21 |
                ((d >> 11) & 1) << 20 | ((d >> 12) & 0xff) << 12 | 0x6f;
        }
        if (op == 1 && (f3 == 6 || f3 == 7)) {
            unsigned rs1 = 8 + ((insn >> 7) & 7);
            Word d = ((insn >> 12) & 1) << 8 | ((insn >> 10) & 3) << 3 |
                ((insn >> 5) & 3) << 6 | ((insn >> 3) & 3) << 1 | ((insn >> 2) & 1) << 5;
            d = sext(d, 9);
            Word imm = ((d & 0x1000) << 19) | ((d & 0x7e0) << 20) |
                ((d & 0x1e) << 7) | ((d & 0x800) >> 4);
            return imm | (rs1 << 15) | ((f3 == 6 ? 0u : 1u) << 12) | 0x63;
        }
        if (op == 0 && f3 == 2) {
            unsigned r = 8 + ((insn >> 2) & 7), b = 8 + ((insn >> 7) & 7);
            Word imm = ((insn >> 10) & 7) << 3 | ((insn >> 5) & 1) << 6 |
                ((insn >> 6) & 1) << 2;
            return (imm << 20) | (b << 15) | (2 << 12) | (r << 7) | 3;
        }
        if (op == 0 && f3 == 6) {
            unsigned r = 8 + ((insn >> 2) & 7), b = 8 + ((insn >> 7) & 7);
            Word imm = ((insn >> 10) & 7) << 3 | ((insn >> 5) & 1) << 6 |
                ((insn >> 6) & 1) << 2;
            return ((imm & 0xfe0) << 20) | (r << 20) | (b << 15) | (2 << 12) |
                ((imm & 0x1f) << 7) | 0x23;
        }
        return 0x13;
    }

    void write_reg(Core& c, unsigned rd, Word value) { if (rd) c.reg[rd] = value; }

    void finish_load(int id) {
        Core& c = core[id];
        Word value = c.load_value >> (8 * (c.load_ea & 3));
        unsigned f = c.load_funct3;
        if (f == 0) value = sext(value & 255, 8);
        else if (f == 1) value = sext(value & 65535, 16);
        else if (f == 4) value &= 255;
        else if (f == 5) value &= 65535;
        write_reg(c, c.load_rd, value);
        retire(c, c.load_pc, c.load_next, c.load_inst, true, c.load_ea, value);
        c.pc = c.load_next;
        c.load_pending = false;
        c.next = cycle + 2 + split_penalty(c, c.pc);
    }

    int split_penalty(Core& c, Word pc) {
        Word half = image_half(c, pc);
        return ((pc & 2) && (half & 3) == 3) ? 2 : 0;
    }
    Word image_half(Core& c, Word pc) {
        unsigned a = pc & 0x3fff;
        return c.image[a] | (Word(c.image[(a + 1) & 0x3fff]) << 8);
    }
    Word image_word(Core& c, Word pc) {
        return image_half(c, pc) | (image_half(c, pc + 2) << 16);
    }

    bool forward_load(Core& c, Store& s, Word ea, unsigned size, Word& value, bool& full) {
        Word p;
        bool valid, cached;
        p = physical(ea, valid, cached);
        unsigned shift = ea & 3;
        unsigned need = size == 4 ? 15u : ((1u << size) - 1u) << shift;
        Word merged = 0;
        unsigned covered = 0;
        for (auto it = c.stores.rbegin(); it != c.stores.rend(); ++it) {
            if (!it->valid || it->p != p) continue;
            for (unsigned lane = 0; lane < 4; ++lane) if ((it->mask & (1u << lane)) && !(covered & (1u << lane))) {
                merged |= it->data & (0xffu << (8 * lane));
                covered |= 1u << lane;
            }
        }
        full = (covered & need) == need;
        s.p = p;
        s.cached = cached;
        s.valid = valid;
        if (full) {
            value = merged;
            return true;
        }
        return false;
    }

    void begin_load(Core& c, int id, Word pc, Word next, Word inst, unsigned rd,
                    unsigned f3, Word ea) {
        unsigned size = (f3 == 0 || f3 == 4) ? 1 : (f3 == 1 || f3 == 5) ? 2 : 4;
        if ((ea & (size - 1)) != 0) { c.pc = 0; c.next = cycle + 4; return; }
        Store location;
        Word forwarded = 0;
        bool full = false;
        forward_load(c, location, ea, size, forwarded, full);
        c.load_pending = true;
        c.load_cached = location.cached;
        c.load_rd = rd;
        c.load_funct3 = f3;
        c.load_ea = ea;
        c.load_pc = pc;
        c.load_next = next;
        c.load_inst = inst;
        if (!location.valid) {
            c.load_time = cycle + 1;
            c.load_value = 0;
        } else if (full) {
            c.load_time = cycle;
            c.load_value = forwarded;
        } else if (!location.cached) {
            Store recent = last_direct_store[id];
            unsigned needed = size == 4 ? 15u : ((1u << size) - 1u) << (ea & 3);
            if (recent.valid && recent.p == location.p && (recent.mask & needed) == needed &&
                cycle - last_direct_store_time[id] <= 7) {
                c.load_time = cycle;
                c.load_value = recent.data;
            } else {
            int request = cycle;
            if (c.direct_burst_count >= 3)
                request = std::max(request, c.direct_burst_start + 4 * c.direct_burst_count + 4 - (c.direct_burst_count == 4 ? 4 : 0));
            c.load_time = memory_read(location.p, request, false, id);
            unsigned request_bank = (location.p >> 6) & 3;
            if (int(request_bank) == last_write_bank && request < last_write_cycle + 7)
                c.load_time += last_write_cycle + 7 - request;
            if (c.direct_burst_count == 2) c.load_time -= 2;
            c.load_value = read_word(location.p);
            for (const Store& pending : c.stores) if (pending.valid && pending.p == location.p)
                for (unsigned lane = 0; lane < 4; ++lane) if (pending.mask & (1u << lane))
                    c.load_value = (c.load_value & ~(0xffu << (8 * lane))) | (pending.data & (0xffu << (8 * lane)));
            }
        } else {
            int way = find_line(location.p);
            if (way >= 0 && !port[id].pending) {
                touch_lru((location.p >> 2) & 7, way);
                c.load_time = cycle + 1;
                c.load_value = cache_read(location.p);
                for (const Store& pending : c.stores) if (pending.valid && pending.p == location.p)
                    for (unsigned lane = 0; lane < 4; ++lane) if (pending.mask & (1u << lane))
                        c.load_value = (c.load_value & ~(0xffu << (8 * lane))) | (pending.data & (0xffu << (8 * lane)));
            } else if (!port[id].pending) {
                port[id] = {};
                port[id].pending = true;
                port[id].load = true;
                port[id].core = id;
                port[id].p = location.p;
                unsigned set = (location.p >> 2) & 7;
                unsigned way = choose_way(set);
                Line& victim = cache[set][way];
                port[id].victim_dirty = victim.valid && victim.dirty;
                port[id].victim_p = (victim.tag << 5) | (set << 2);
                int other = id ^ 1;
                if (port[other].pending && (port[other].p & ~3u) == (location.p & ~3u)) {
                    port[id].share = other;
                    port[id].victim_dirty = false;
                    port[id].ready = port[other].ready;
                    c.load_time = port[id].ready;
                } else {
                    port[id].ready = limit;
                    if (refill_busy) c.load_time = limit;
                    else start_cache_refill(id);
                }
            } else {
                c.load_pending = false;
            }
        }
        c.direct_burst_count = 0;
        if (c.load_pending && c.load_time == cycle) finish_load(id);
    }

    void start_cache_refill(int id) {
        CachePort& p = port[id];
        p.ready = memory_read(p.p, cycle, true) + (p.victim_dirty ? 15 : 0) + p.extra_delay;
        if (p.victim_dirty) {
            for (Bank& b : bank) if (b.pre_start >= 0) { b.pre_start += 15; b.pre_end += 15; }
            if (power_start >= 0) power_start += 15;
        }
        if (p.extra_delay) {
            for (Bank& b : bank) if (b.pre_start >= 0) { ++b.pre_start; ++b.pre_end; }
            if (power_start >= 0) ++power_start;
        }
        if (p.load) core[id].load_time = p.ready;
        refill_busy = true;
        refill_turn = id ^ 1;
    }

    void start_queued_refills() {
        if (refill_busy) return;
        for (int k = 0; k < 2; ++k) {
            int id = refill_turn ^ k;
            if (port[id].pending && port[id].ready == limit && port[id].share < 0) { start_cache_refill(id); return; }
        }
    }

    void complete_cache_port(int id) {
        CachePort& p = port[id];
        if (!p.pending || p.ready > cycle) return;
        Word set = (p.p >> 2) & 7;
        unsigned way = choose_way(set);
        Line& line = cache[set][way];
        if (find_line(p.p) < 0) {
            if (p.victim_dirty) for (unsigned i = 0; i < 4; ++i)
                write_word(p.victim_p + i, line.data[i], 15);
            line.valid = true;
            line.dirty = false;
            line.tag = p.p >> 5;
            for (unsigned i = 0; i < 4; ++i) line.data[i] = read_word((p.p & ~3u) + i);
        }
        if (p.load) {
            Core& c = core[id];
            c.load_value = line.data[p.p & 3];
            c.load_time = cycle;
            touch_lru(set, way);
        } else {
            for (unsigned lane = 0; lane < 4; ++lane) if (p.mask & (1u << lane)) {
                Word& w = line.data[p.p & 3];
                w = (w & ~(0xffu << (8 * lane))) | (p.data & (0xffu << (8 * lane)));
            }
            line.dirty = true;
            touch_lru(set, way);
        }
        p.pending = false;
        if (p.share < 0) refill_busy = false;
    }

    void service_cache_store(int id) {
        Core& c = core[id];
        if (c.stores.empty() || !c.stores.front().cached || port[id].pending) return;
        Store s = c.stores.front();
        int way = find_line(s.p);
        if (way >= 0) {
            Line& line = cache[(s.p >> 2) & 7][way];
            for (unsigned lane = 0; lane < 4; ++lane) if (s.mask & (1u << lane)) {
                Word& w = line.data[s.p & 3];
                w = (w & ~(0xffu << (8 * lane))) | (s.data & (0xffu << (8 * lane)));
            }
            line.dirty = true;
            touch_lru((s.p >> 2) & 7, way);
        } else {
            port[id] = {};
            port[id].pending = true;
            port[id].load = false;
            port[id].extra_delay = first_cached_store ? 1 : 0;
            first_cached_store = false;
            port[id].core = id;
            port[id].p = s.p;
            port[id].mask = s.mask;
            port[id].data = s.data;
            unsigned set = (s.p >> 2) & 7;
            unsigned way = choose_way(set);
            Line& victim = cache[set][way];
            port[id].victim_dirty = victim.valid && victim.dirty;
            port[id].victim_p = (victim.tag << 5) | (set << 2);
            int other = id ^ 1;
            if (port[other].pending && (port[other].p & ~3u) == (s.p & ~3u)) {
                port[id].share = other;
                port[id].victim_dirty = false;
                port[id].ready = port[other].ready;
            } else {
                port[id].ready = limit;
                if (!refill_busy) start_cache_refill(id);
            }
        }
        c.stores.pop_front();
    }

    void service_direct_stores() {
        for (int k = 0; k < 2; ++k) {
            int id = admission ^ k;
            Core& c = core[id];
            if (c.stores.empty() || c.stores.front().cached) continue;
            if (writes.size() >= 5) continue;
            WriteTxn tx{c.stores.front(), id, cycle};
            writes.push_back(tx);
            last_direct_store[id] = tx.store;
            last_direct_store_time[id] = cycle;
            write_word(tx.store.p, tx.store.data, tx.store.mask);
            c.stores.pop_front();
            admission = id ^ 1;
        }
        if (cycle < next_write || writes.empty()) return;
        size_t selected = writes.size();
        for (size_t i = 0; i < writes.size(); ++i) {
            unsigned candidate_bank = (writes[i].store.p >> 6) & 3;
            if (cycle >= bank_write_ready[candidate_bank]) { selected = i; break; }
        }
        if (selected == writes.size()) return;
        WriteTxn tx = writes[selected];
        writes.erase(writes.begin() + selected);
        Word p = tx.store.p;
        unsigned b = (p >> 6) & 3;
        Word row = (p >> 8) & 0x1ff;
        bool closed = !bank[b].open || (bank[b].pre_start >= 0 && cycle >= bank[b].pre_start);
        bool activates = closed || bank[b].row != row;
        if (activates) {
            if (activated[b]) { refresh_traffic = true; refresh_direct = true; }
            activated[b] = true;
        }
        int spacing = 2;
        int latency = 2;
        if (!closed && bank[b].row != row) { spacing = 2; latency = 26; }
        else if (closed) { spacing = 2; latency = 2; }
        else if (int(b) == last_write_bank) { spacing = 4; latency = 4; }
        int source = tx.source;
        if (last_store_bank[source] >= 0 && int(b) != last_store_bank[source]) {
            if (prior_store_bank[source] == last_store_bank[source] && store_turns[source]++ >= 1) spacing += 2;
            prior_store_bank[source] = last_store_bank[source];
            last_store_bank[source] = b;
        } else if (last_store_bank[source] < 0) last_store_bank[source] = b;
        else prior_store_bank[source] = last_store_bank[source];
        next_write = cycle + spacing;
        bank_write_ready[b] = cycle + latency;
        last_write_bank = b;
        last_write_cycle = cycle;
        bank[b].open = true;
        bank[b].row = row;
        bank[b].pre_start = cycle + latency + 7;
        bank[b].pre_end = cycle + latency + 13;
        write_word(p, tx.store.data, tx.store.mask);
    }

    void service_ports() {
        for (int id = 0; id < 2; ++id) if (port[id].pending && port[id].share >= 0) {
            port[id].ready = port[port[id].share].ready;
            if (port[id].load) core[id].load_time = port[id].ready;
        }
        for (int id = 0; id < 2; ++id) complete_cache_port(id);
        start_queued_refills();
        for (int id = 0; id < 2; ++id) {
            Core& c = core[id];
            if (!c.stores.empty() && c.stores.front().cached) service_cache_store(id);
        }
        service_direct_stores();
    }

    void step_core(int id) {
        Core& c = core[id];
        if (c.halted) return;
        if (c.load_pending) {
            if (c.load_time <= cycle && !(c.load_time == cycle && port[id].pending)) finish_load(id);
            return;
        }
        if (cycle < c.next) return;
        Word pc = c.pc;
        Word raw = image_half(c, pc);
        bool compact = (raw & 3) != 3;
        Word inst = compact ? expand_compact(raw) : image_word(c, pc);
        unsigned width = compact ? 2 : 4;
        Word next = pc + width;
        unsigned opc = inst & 0x7f;
        unsigned rd = (inst >> 7) & 31, f3 = (inst >> 12) & 7, rs1 = (inst >> 15) & 31;
        unsigned rs2 = (inst >> 20) & 31, f7 = inst >> 25;
        Word a = c.reg[rs1], b = c.reg[rs2], imm = sext(inst >> 20, 12), result = 0;
        bool mem = false, store = false;
        if (opc == 0x37) result = inst & 0xfffff000u;
        else if (opc == 0x17) result = pc + (inst & 0xfffff000u);
        else if (opc == 0x13) {
            switch (f3) {
                case 0: result = a + imm; break;
                case 2: result = S64(static_cast<std::int32_t>(a)) < S64(static_cast<std::int32_t>(imm)); break;
                case 3: result = a < imm; break;
                case 4: result = a ^ imm; break;
                case 6: result = a | imm; break;
                case 7: result = a & imm; break;
                case 1: result = a << ((inst >> 20) & 31); break;
                case 5: result = f7 == 0x20 ? Word(static_cast<std::int32_t>(a) >> ((inst >> 20) & 31)) : a >> ((inst >> 20) & 31); break;
                default: break;
            }
            write_reg(c, rd, result);
        } else if (opc == 0x33) {
            int extra = 0;
            if (f7 == 1) {
                if (f3 <= 3) {
                    Word magnitude = b;
                    if (f3 == 1) {
                        std::int64_t sb = static_cast<std::int32_t>(b);
                        magnitude = sb < 0 ? Word(-sb) : sb;
                    }
                    extra = bit_length(magnitude);
                    U64 product;
                    if (f3 == 0) product = U64(a) * U64(b);
                    else if (f3 == 1) product = U64(S64(static_cast<std::int32_t>(a)) * S64(static_cast<std::int32_t>(b)));
                    else if (f3 == 2) product = U64(S64(static_cast<std::int32_t>(a)) * S64(U64(b)));
                    else product = U64(a) * U64(b);
                    result = f3 == 0 ? Word(product) : Word(product >> 32);
                } else {
                    extra = 32;
                    if (f3 == 4) result = b == 0 ? 0xffffffffu : (a == 0x80000000u && b == 0xffffffffu ? a : Word(std::int32_t(a) / std::int32_t(b)));
                    else if (f3 == 5) result = b ? a / b : 0xffffffffu;
                    else if (f3 == 6) result = b == 0 ? a : (a == 0x80000000u && b == 0xffffffffu ? 0 : Word(std::int32_t(a) % std::int32_t(b)));
                    else result = b ? a % b : a;
                }
            } else {
                switch (f3) {
                    case 0: result = f7 == 0x20 ? a - b : a + b; break;
                    case 1: result = a << (b & 31); break;
                    case 2: result = std::int32_t(a) < std::int32_t(b); break;
                    case 3: result = a < b; break;
                    case 4: result = a ^ b; break;
                    case 5: result = f7 == 0x20 ? Word(std::int32_t(a) >> (b & 31)) : a >> (b & 31); break;
                    case 6: result = a | b; break;
                    case 7: result = a & b; break;
                }
            }
            write_reg(c, rd, result);
            retire(c, pc, next, inst, false, 0, 0, extra);
            c.pc = next;
            c.next = cycle + extra + 2 + split_penalty(c, next);
            return;
        } else if (opc == 0x03 || opc == 0x23) {
            mem = true;
            store = opc == 0x23;
            if (store) imm = sext(((inst >> 25) << 5) | ((inst >> 7) & 31), 12);
            Word ea = a + imm;
            if (store) {
                unsigned size = f3 == 0 ? 1 : f3 == 1 ? 2 : 4;
                if ((ea & (size - 1)) != 0) { c.pc = 0; c.next = cycle + 4; return; }
                bool valid, cached;
                Word p = physical(ea, valid, cached);
                if (c.stores.size() >= 4) return;
                Word operand = b & (size == 1 ? 255 : size == 2 ? 65535 : 0xffffffffu);
                retire(c, pc, next, inst, true, ea, operand);
                c.pc = next;
                c.next = cycle + 2 + split_penalty(c, next);
                if (valid) {
                    Store s;
                    s.p = p;
                    s.cached = cached;
                    s.valid = true;
                    unsigned shift = ea & 3;
                    s.mask = (size == 4 ? 15u : ((1u << size) - 1u)) << shift;
                    s.data = operand << (8 * shift);
                    c.stores.push_back(s);
                    if (!cached) {
                        if (!c.direct_burst_count) c.direct_burst_start = cycle;
                        ++c.direct_burst_count;
                    }
                }
                return;
            }
            begin_load(c, id, pc, next, inst, rd, f3, ea);
            return;
        } else if (opc == 0x63) {
            bool take = false;
            switch (f3) {
                case 0: take = a == b; break;
                case 1: take = a != b; break;
                case 4: take = std::int32_t(a) < std::int32_t(b); break;
                case 5: take = std::int32_t(a) >= std::int32_t(b); break;
                case 6: take = a < b; break;
                case 7: take = a >= b; break;
            }
            Word offset = sext(((inst >> 31) << 12) | (((inst >> 7) & 1) << 11) |
                (((inst >> 25) & 0x3f) << 5) | (((inst >> 8) & 15) << 1), 13);
            if (take) next = pc + offset;
            auto& pred = c.predict[(pc >> 1) & 15];
            Word predicted = pred.valid && pred.pc == pc && pred.taken ? pred.target : pc + width;
            int penalty = predicted == next ? 0 : 2;
            pred.valid = true;
            pred.pc = pc;
            pred.taken = take;
            if (take) pred.target = next;
            retire(c, pc, next, inst);
            c.pc = next;
            c.next = cycle + 2 + penalty + split_penalty(c, next);
            return;
        } else if (opc == 0x6f || opc == 0x67) {
            if (opc == 0x6f) {
                Word offset = sext(((inst >> 31) << 20) | (((inst >> 12) & 0xff) << 12) |
                    (((inst >> 20) & 1) << 11) | (((inst >> 21) & 0x3ff) << 1), 21);
                next = pc + offset;
            } else next = (a + imm) & ~1u;
            write_reg(c, rd, pc + width);
            int penalty = next == pc + width ? 0 : 2;
            retire(c, pc, next, inst);
            c.pc = next;
            c.next = cycle + 2 + penalty + split_penalty(c, next);
            return;
        } else if (inst == 0x00100073) {
            c.halted = true;
            return;
        } else if (opc == 0x0f) {
            if (!c.stores.empty()) return;
            if (inst == 0x100f) {
                retire(c, pc, next, inst);
                c.pc = next;
                c.next = cycle + 4 + split_penalty(c, next);
                return;
            }
        } else {
            c.pc = 0;
            c.next = cycle + 4;
            return;
        }
        (void)mem;
        write_reg(c, rd, result);
        retire(c, pc, next, inst);
        c.pc = next;
        c.next = cycle + 2 + split_penalty(c, next);
    }

    void run() {
        started = true;
        for (cycle = 0; cycle <= limit && !timeout; ++cycle) {
            if (cycle == refresh_at) {
                refresh_at += 128;
                ++refresh_pending;
            }
            bool memory_busy = !writes.empty() || port[0].pending || port[1].pending;
            for (const Core& c : core) memory_busy = memory_busy || (c.load_pending && !c.load_cached) || !c.stores.empty();
            idle_run = memory_busy ? 0 : idle_run + 1;
            bool direct_read_active = (core[0].load_pending && !core[0].load_cached) || (core[1].load_pending && !core[1].load_cached);
            bool direct_write_active = !writes.empty() || !core[0].stores.empty() || !core[1].stores.empty();
            bool force_refresh = refresh_direct && ((direct_read_active && refresh_pending >= 1) || (direct_write_active && refresh_pending >= 5));
            if (refresh_pending && (force_refresh || (idle_run >= 1 && (idle_run >= 64 || (refresh_traffic && (refresh_pending >= 5 || refresh_warm)))))) {
                ++refresh_debt;
                refresh_pending = 0;
                if (idle_run < 64) refresh_warm = true;
            }
            service_ports();
            step_core(0);
            step_core(1);
            if (core[0].halted && core[1].halted && !core[0].load_pending && !core[1].load_pending &&
                core[0].stores.empty() && core[1].stores.empty() && writes.empty() &&
                !port[0].pending && !port[1].pending) {
                done = true;
                ++cycle;
                break;
            }
        }
        if (!done) { timeout = true; done = true; }
        std::stable_sort(records.begin(), records.end(), [](const Record& a, const Record& b) {
            return std::tie(a.time, a.core) < std::tie(b.time, b.core);
        });
    }
};

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name), impl_(new Impl) {
    target.register_b_transport(this, &DeviceVP::transport);
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    Word addr = tx.get_address();
    Word value = 0;
    if (tx.get_data_length() == 4 && tx.get_data_ptr()) {
        for (int i = 0; i < 4; ++i) value |= Word(tx.get_data_ptr()[i]) << (8 * i);
    }
    bool read = tx.get_command() == tlm::TLM_READ_COMMAND;
    bool write = tx.get_command() == tlm::TLM_WRITE_COMMAND;
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
    if (write && addr == 0x40000000) {
        if (value & 2) { impl_->reset(); impl_->done = true; }
        if (value & 1) impl_->run();
    } else if (read && addr == 0x40000004) value = limit;
    else if (read && addr == 0x40000008) {
        value = (impl_->done ? 1 : 0) | (impl_->timeout ? 2 : 0) | (Word(impl_->records.size()) << 8);
    } else if (read && addr >= 0x40000100 && addr < 0x40000500 && ((addr - 0x40000100) & 15) < 16) {
        unsigned index = (addr - 0x40000100) >> 4;
        unsigned word = ((addr - 0x40000100) & 15) >> 2;
        if (index < impl_->records.size()) {
            const Record& r = impl_->records[index];
            if (word == 0) value = r.core | (r.index << 1);
            else if (word == 1) value = r.delta;
            else if (word == 2) value = r.crc;
        }
    } else if (write && addr < 0x8000) {
        unsigned id = addr >> 14;
        unsigned offset = addr & 0x3fff;
        for (unsigned i = 0; i < 4; ++i) impl_->core[id].image[(offset + i) & 0x3fff] = value >> (8 * i);
    } else if (write && ((addr >> 28) == 1 || (addr >> 28) == 2)) {
        bool valid, cached;
        Word p = Impl::physical(addr, valid, cached);
        impl_->write_word(p, value, 15);
    } else if (!read && !write) tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    if (read) {
        for (int i = 0; i < 4; ++i) tx.get_data_ptr()[i] = value >> (8 * i);
    }
}
