#pragma once
#include "timing.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <vector>
#include <stdexcept>

namespace texcore {
using u32 = uint32_t;
using u64 = uint64_t;
using Line = std::array<u32, 4>;
using Params = texture::Timing;

// Numeric opcodes follow the kit. Operand getters exclude immediate fields
// so their bit patterns cannot create false register dependencies.
struct Instruction {
    u32 word = 0;
    int op = 0, rd = 0, x = 0, y = 0;
    explicit Instruction(u32 w = 0)
        : word(w), op(w >> 26), rd((w >> 22) & 15), x((w >> 18) & 15), y((w >> 14) & 15) {}
    int a() const { return (op <= 7 || (op >= 9 && op <= 13) || op == 15 || sample()) ? x : 0; }
    int b() const { return (op <= 4 || (op >= 9 && op <= 13) || op == 15) ? y : 0; }
    int dest() const { return (op <= 10 || op == 19 || op == 20) ? rd : 0; }
    bool quad() const { return (op >= 15 && op <= 18) || op == 21; }
    bool sample() const { return op == 20 || op == 21; }
    bool lanes() const { return op >= 16 && op <= 19; }
    bool hazard(int r) const { return r && (a() == r || b() == r || dest() == r); }
    bool taken(u32 lhs, u32 rhs) const {
        return op == 14 || (op == 11 && lhs == rhs) || (op == 12 && lhs != rhs) ||
               (op == 13 && lhs < rhs);
    }
    int next(int pc, u32 lhs, u32 rhs) const {
        int relative = taken(lhs, rhs) ? int((word >> 4) & 1023) : 1;
        return op == 14 ? int(word & 1023) : (pc + relative) & 1023;
    }
    u64 packet(int tag, u32 uv, int grad) const {
        u64 header =
            (tag << 8) | ((op == 21) << 7) | (((word >> 11) & 3) << 5) | ((word >> 13) & 31);
        return (header << 39) | (u64(uv & 4095) << 27) | (u64((uv >> 16) & 4095) << 15) | grad;
    }
    u32 eval(u32 a, u32 b) const;
};
inline int gradient(u32 a, u32 b) {
    auto length = [](u32 d) {
        int x = std::abs(int(int16_t(d))), y = std::abs(int(int16_t(d >> 16)));
        return std::max(x, y) + std::min(x, y) / 2;
    };
    auto direction = [](int16_t v) { return v < 0 ? 3 : v != 0; };
    int x = length(a), y = length(b), major = std::max(x, y), minor = std::max(16, std::min(x, y));
    u32 d = x >= y ? a : b;
    int taps = std::clamp((major + minor - 1) / minor, 1, 8);
    int level = 0;
    for (int q = minor / 16; q > 1 && level < 7; q /= 2)
        level++;
    return (taps << 11) | (direction(d) << 9) | (direction(d >> 16) << 7) | (level << 4) |
           ((minor >> level) & 15);
}
inline u32 Instruction::eval(u32 a, u32 b) const {
    int imm = (word >> 6) & 4095;
    switch (op) {
    case 0:
        return a + b;
    case 1:
        return a - b;
    case 2:
        return a & b;
    case 3:
        return a | b;
    case 4:
        return a ^ b;
    case 5:
        return a + u32(imm >= 2048 ? imm - 4096 : imm);
    case 6:
        return a << (imm & 31);
    case 7:
        return a >> (imm & 31);
    case 8:
        return (word >> 6) << 16;
    case 9:
        return a * b;
    case 10:
        return u32(gradient(a, b)) << 17;
    default:
        return 0;
    }
}
struct Input {
    bool ready = true, response = false;
    u64 reply = 0;
};
struct Output {
    bool sending = false, retiring = false, stalled = false, halted = false, error = false;
    u64 packet = 0;
    u32 value = 0;
    int tag = 0;
};
struct Result {
    int index = -1, rd = 0;
    u32 data = 0;
    bool valid() const { return index >= 0; }
};
struct Texture {
    Result result;
    bool complete = false;
};
struct CoreOp {
    Instruction insn;
    int pc = 0, index = -1, slot = 0;
};
struct VectorOp {
    int op = 0, dest = 0, a = 0, b = 0, index = -1, k = 0;
};
struct Product {
    int due, index, reg, lane;
    uint16_t data;
};
struct Commit {
    int tag = 0;
    u32 value = 0;
    bool done = false;
};

class Model {
    const Params p;

public:
    explicit Model(const Params &settings) : p(settings), multiply(p.MUL_LAT - 1) {}
    std::array<u32, 1024> program{};
    std::array<u32, 16> regs{};
    std::array<std::array<uint16_t, 4>, 8> quad{};
    std::array<std::array<int, 4>, 8> usable_at{};
    std::array<Texture, 6> slots{};
    std::array<Commit, 16> rob{};
    int count = 0, head = 0, tail = 0, score = 0, grad = 2048, pc = 0, now = 0;
    int release = 0, lod_due = 0, red_due = 0;
    bool halted = false, error = false, stalled = false;
    CoreOp ex;
    Result tex, alu, lod, red;
    std::deque<Result> multiply;
    std::deque<u64> queue;
    u64 packet = 0;
    bool sending = false;
    VectorOp vec;
    uint16_t low = 0, high = 0;
    std::vector<Product> pending;
    // Negative times denote unproduced lanes. A written lane can still
    // be waiting for forwarding when its destination is free for reuse.
    int ready(int r) const {
        int mask = 0;
        for (int k = 0; k < 4; k++)
            if (usable_at[r][k] >= 0) mask |= 1 << k;
        return mask;
    }
    bool can_read(int r, int lane) const {
        return usable_at[r][lane] >= 0 && usable_at[r][lane] <= now;
    }
    u32 read(int r) const {
        if (!r) return 0;
        if (tex.valid() && tex.rd == r) return tex.data;
        if (alu.valid() && alu.rd == r) return alu.data;
        return regs[r];
    }
    void complete(int j, u32 value) {
        if (rob[j].done) throw std::logic_error("duplicate completion");
        rob[j].done = true;
        rob[j].value = value;
    }
    void write_lane(int j, int r, int k, uint16_t value) {
        quad[r][k] = value;
        usable_at[r][k] = now + p.CHAIN_FWD_LAT;
        if (k == 3) complete(j, (u32(quad[r][1] ^ value) << 16) | (quad[r][0] ^ quad[r][2]));
    }
    // Separate shared urgency from private pipeline and capacity stalls.
    bool hazards(Instruction d, bool &urgent, int free) const;
    void vector_step();
    Output step(int cycle, const Input &in);
};
inline bool Model::hazards(Instruction d, bool &urgent, int free) const {
    bool has_mul = ex.index >= 0 && ex.insn.op == 9;
    bool has_lod = lod.valid() || (ex.index >= 0 && ex.insn.op == 10);
    bool raw = (has_mul || (ex.index >= 0 && ex.insn.op == 10)) && d.hazard(ex.insn.rd);
    for (auto &m : multiply)
        if (m.valid()) {
            raw |= d.hazard(m.rd);
            has_mul = true;
        }
    if (lod.valid()) raw |= d.hazard(lod.rd);
    urgent = score & ((1 << d.a()) | (1 << d.b()) | (1 << d.dest()));
    urgent |= (free < 0 && d.sample()) || (d.quad() && ready(d.rd) != 15);
    if (d.lanes()) urgent |= !can_read(d.x, 0) || (d.op != 19 && !can_read(d.y, 0));
    bool any = false;
    if (d.op == 22) {
        for (auto &s : slots)
            urgent |= s.result.valid();
        for (int j = 0; j < 8; j++)
            any |= ready(j) != 15;
        any |= has_mul || has_lod || red.valid() || vec.index >= 0;
    }
    if (vec.index >= 0)
        any |= d.lanes() || (d.quad() && (d.rd == vec.a || (vec.op != 19 && d.rd == vec.b)));
    if ((d.op == 9 || d.op == 10) && d.rd)
        any |= (ex.index >= 0 && ex.insn.op <= 8 && d.rd == ex.insn.rd) ||
               (tex.valid() && tex.rd == d.rd);
    return urgent || raw || any || count == 16 || (d.op == 19 && red.valid()) ||
           ((d.op == 10 || d.sample()) && has_lod);
}

inline void Model::vector_step() {
    if (vec.index >= 0) {
        auto [op, r, a, b, index, k] = vec;
        bool reduce = op == 19;
        bool ready_a = (!reduce && a == r) || can_read(a, k);
        bool ready_b = reduce || b == r || can_read(b, k);
        if (ready_a && ready_b) {
            u32 x = quad[a][k];
            if (reduce) {
                if (k == 0) low = x;
                if (k == 1) low += x;
                if (k == 2) high = x;
                if (k == 3) {
                    red = {index, r, ((high ^ x) << 16) | low};
                    red_due = now + p.QREDUCE_LAT;
                }
            } else {
                u32 y = quad[b][k];
                u32 answer = op == 16 ? x + y : x * y + (op == 18 ? quad[r][k] : 0);
                int lat = op == 16 ? p.QALU_LAT : p.QMUL_LAT;
                pending.push_back({now + lat - 1, index, r, k, uint16_t(answer)});
            }
            if (++vec.k == 4) vec.index = -1;
        }
    }
    for (auto it = pending.begin(); it != pending.end();) {
        if (it->due == now) {
            write_lane(it->index, it->reg, it->lane, it->data);
            it = pending.erase(it);
        } else
            ++it;
    }
}

inline Output Model::step(int cycle, const Input &in) {
    now = cycle;
    Output out;
    out.sending = !queue.empty();
    out.packet = out.sending ? queue.front() : 0;
    out.retiring = count && rob[head].done;
    out.tag = out.retiring ? rob[head].tag : 0;
    out.value = out.retiring ? rob[head].value : 0;
    out.stalled = stalled;
    out.halted = halted;
    out.error = error;
    Instruction d(program[pc]);
    int free = -1, finished = -1;
    for (int i = 5; i >= 0; i--) {
        if (!slots[i].result.valid()) free = i;
        if (slots[i].complete) finished = i;
    }
    // Pick from the previous edge. A discard to r0 needs no write port.
    std::array<Result, 5> writers = {finished < 0 ? Result{} : slots[finished].result,
                                     now >= red_due ? red : Result{}, multiply.back(),
                                     now >= lod_due ? lod : Result{}, alu};
    int grants = 0;
    bool occupied = false;
    for (int k = 0; k < 5; k++)
        if (writers[k].valid() && (!occupied || !writers[k].rd)) {
            grants |= 1 << k;
            occupied |= writers[k].rd != 0;
        }
    bool freeze = alu.valid() && !(grants & 16);
    bool pause = multiply.back().valid() && !(grants & 4);
    bool dispatch = sending && release <= now && queue.size() < 2 && !freeze;
    bool hold = freeze || (sending && !dispatch);
    Instruction e = ex.insn;
    bool blocked = hold || (pause && ex.index >= 0 && e.op == 9);
    bool execute = ex.index >= 0 && !blocked;
    u32 a = read(e.a()), b = read(e.b());
    bool redirect = execute && e.taken(a, b);
    bool urgent = false;
    bool interlock = hazards(d, urgent, free);
    stalled = !halted && d.op < 23 && !redirect && urgent;
    bool issuing = !halted && d.op < 23 && !redirect && !interlock && !blocked;
    if (d.op >= 23 && count == 0) {
        halted = true;
        error = d.op != 23;
    }
    if (out.retiring) {
        rob[head].done = false;
        head = (head + 1) % 16;
        --count;
    }
    if (out.sending && in.ready) queue.pop_front();
    if (dispatch) {
        queue.push_back(packet);
        release = now + p.OSQ_ISSUE_GAP;
    }
    for (int k = 0; k < 5; k++)
        if (grants & (1 << k)) {
            auto w = writers[k];
            if (w.rd) regs[w.rd] = w.data;
            complete(w.index, w.rd ? w.data : 0);
            if (k < 2) score &= ~(1 << w.rd);
            if (k == 0) slots[finished] = Texture{};
            if (k == 1) red = Result{};
            if (k == 3) {
                grad = w.data >> 17;
                lod = Result{};
            }
        }
    vector_step();
    if (in.response) {
        int s = in.reply >> 35;
        auto &slot = slots.at(s);
        if ((in.reply >> 34) & 1) {
            int k = (in.reply >> 32) & 3;
            write_lane(slot.result.index, slot.result.rd, k, uint16_t(in.reply));
            if (k == 3) slot = Texture{};
        } else {
            slot.complete = true;
            slot.result.data = in.reply;
        }
    }
    if (!freeze) alu = tex;
    if (!hold) {
        tex = Result{};
        sending = false;
        if (execute && e.op <= 8) tex = {ex.index, e.rd, e.eval(a, b)};
        if (execute && e.sample()) {
            sending = true;
            packet = e.packet(ex.slot, a, grad);
        }
    }
    if (!pause) {
        multiply.pop_back();
        multiply.push_front(execute && e.op == 9 ? Result{ex.index, e.rd, a * b} : Result{});
    }
    if (execute) {
        if (e.op == 10) {
            lod = {ex.index, e.rd, e.eval(a, b)};
            lod_due = now + p.LOD_LAT - 1;
        }
        if (e.op == 15) {
            quad[e.rd] = {uint16_t(a), uint16_t(a >> 16), uint16_t(b), uint16_t(b >> 16)};
            usable_at[e.rd].fill(now + p.CHAIN_FWD_LAT);
            complete(ex.index, a ^ b);
        }
        if (e.op >= 11 && e.op <= 14) {
            int next = e.next(ex.pc, a, b);
            complete(ex.index, next | (redirect << 10));
            if (redirect) pc = next;
        }
        if (e.op == 22) complete(ex.index, 0);
    }
    if (!blocked) ex.index = -1;
    // Issue uses availability sampled before any retire or response.
    if (issuing) {
        if (d.sample()) slots[free].result = {tail, d.rd, 0};
        if (d.lanes())
            vec = {d.op, d.rd, d.x, d.y, tail, 0};
        else
            ex = {d, pc, tail, free};
        if ((d.op == 19 || d.op == 20) && d.rd) score |= 1 << d.rd;
        if (d.quad()) usable_at[d.rd].fill(-1);
        rob[tail].tag = d.quad() ? 192 + d.rd : d.dest() ? 64 + d.rd : 0;
        pc = (pc + 1) % 1024;
        tail = (tail + 1) % 16;
        ++count;
    }
    return out;
}
} // namespace texcore
