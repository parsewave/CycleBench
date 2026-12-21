#pragma once
#include "types.h"

namespace vp {
struct Divider {
    Division latch[3]{}, active{};
    int credit[3]{}, owner = 0, left = 0, cost = 0;

    // New submissions enter after selection. The result can feed execution
    // on the last service edge. A new owner is selected on a later edge.
    Quotient service() {
        if (left) {
            for (int c = 0; c < 3; c++)
                if (latch[c].valid) credit[c] = std::min(63, credit[c] + 1);
            if (--left) return {};
            credit[owner] = std::max(0, credit[owner] - cost);
            Word a = active.x, b = active.y;
            return {true, active.remainder ? (b ? a % b : a) : (b ? a / b : ~0u)};
        }
        int best = -1;
        for (int k = 1; k <= 3; ++k) {
            int c = (owner + k) % 3;
            if (latch[c].valid && (best < 0 || credit[c] > credit[best])) best = c;
        }
        if (best >= 0) {
            owner = best;
            active = latch[owner];
            latch[owner].valid = false;
            Word a = active.x, b = active.y;
            int digits = (!b || a < b) ? 0 : 1 + (__builtin_clz(b) - __builtin_clz(a)) / 2;
            left = cost = digits ? timing::SetupCycles + digits : timing::FastCycles;
        }
        return {};
    }
};

struct ReturnStack {
    int top = 0, depth = 0, links[4]{};
    int peek() const { return links[(top + 3) % 4]; }
    void push(int v) {
        links[top] = v & 1023;
        top = (top + 1) % 4;
        depth = std::min(depth + 1, 4);
    }
    void pop() {
        if (depth) {
            --depth;
            top = (top + 3) % 4;
        }
    }
};

struct Prediction {
    bool active = false, known = false, taken = false, local = false, global = false;
    int pc = 0, next = 0, history = 0, type = 0;
    ReturnStack stack;
};

struct FrontEnd {
    struct Target {
        int pc = -1, dest = 0, type = 0;
    };
    Target btb[16]{};
    std::array<int, 64> local{}, choice{};
    std::array<int, 256> global{};
    int pc = 0, history = 0;
    ReturnStack stack;
    FrontEnd() {
        local.fill(timing::LocalStart);
        global.fill(timing::GlobalStart);
        choice.fill(timing::ChoiceStart);
    }

    Prediction predict(bool missedConditional) const {
        // A conditional first identified by decode predicted fall-through.
        int h = missedConditional ? (history << 1) & 255 : history;
        const auto &target = btb[pc % 16];
        Prediction p;
        p.active = true;
        p.history = h;
        p.stack = stack;
        p.pc = pc;
        p.type = target.type;
        p.local = local[pc % 64] >= 2;
        p.global = global[(pc ^ h) & 255] >= 2;
        p.known = target.pc == pc && p.type == 0;
        bool direction = choice[h % 64] >= 2 ? p.global : p.local;
        p.taken = target.pc == pc && (p.known ? direction : p.type != RET || stack.depth);
        p.next = !p.taken ? (pc + 1) % 1024 : p.type == RET ? stack.peek() : target.dest;
        return p;
    }
    void accept(const Prediction &p) {
        pc = p.next;
        history = p.known ? (2 * p.history + p.taken) & 255 : p.history;
        if (p.taken && p.type == CALL) stack.push(p.pc + 1);
        if (p.taken && p.type == RET) stack.pop();
    }
    void resolve(const Prediction &p, int op, bool taken, int dest, bool redirect) {
        bool conditional = op >= BEQ && op <= BLTU;
        auto update = [](int &n, bool up) { n = std::clamp(n + (up ? 1 : -1), 0, 3); };
        if (conditional) {
            update(local[p.pc % 64], taken);
            update(global[(p.history ^ p.pc) & 255], taken);
            if (p.local != p.global) update(choice[p.history % 64], p.global == taken);
        }
        if (taken) btb[p.pc % 16] = {p.pc, dest, conditional ? 0 : op};
        if (redirect) {
            pc = dest;
            history = conditional ? (2 * p.history + taken) & 255 : p.history;
            stack = p.stack;
            if (op == CALL) stack.push(p.pc + 1);
            if (op == RET) stack.pop();
        }
    }
};

struct Instruction {
    int op, ra, rb, dst, imm;
    explicit Instruction(Word bits) {
        op = bits >> 26;
        dst = bits >> 22 & 15;
        imm = bits & 65535;
        ra = bits >> 18 & 15;
        rb = (op <= REMU || op == SCW) ? (bits >> 14 & 15) : 0;
        if (op == LUI || op == FENCE) ra = 0;
        if (op == STW || op == STH) rb = dst;
        if (op >= BEQ) {
            rb = ra;
            ra = dst;
        }
        if ((op >= STW && op <= FENCE) || op >= BEQ) dst = op == CALL ? 14 : 0;
        if (dst == 15) dst = 0;
    }
    bool conditional() const { return op >= BEQ && op <= BLTU; }
};

struct Execute {
    Prediction pred;
    int op = 0, dst = 0, imm = 0;
    Word a = 0, b = 0;
    bool late() const { return (op >= SHADD && op <= SRLV) || (op >= LDW && op <= LRW) || op == SCW; }
    bool taken() const {
        switch (op) {
        case BEQ:
            return a == b;
        case BNE:
            return a != b;
        case BLTU:
            return a < b;
        default:
            return op >= JMP && op <= RET;
        }
    }
    Word value(Word quotient) const {
        switch (op) {
        case ADD:
            return a + b;
        case SUB:
            return a - b;
        case AND:
            return a & b;
        case OR:
            return a | b;
        case XOR:
            return a ^ b;
        case SLT:
            return int32_t(a) < int32_t(b);
        case SHADD:
            return a * 4;
        case ROTXOR:
            return (a >> 7) | (a << 25);
        case MUL16:
            return a & 65535;
        case SRLV:
            return a;
        case DIVU:
        case REMU:
            return quotient;
        case LUI:
            return Word(imm) << 16;
        case CALL:
            return (pred.pc + 1) % 1024;
        default:
            return a + ((imm & 4095) ^ 2048) - 2048;
        }
    }
};

struct MemoryStage {
    bool active = false;
    int op = 0, dst = 0, next = 0;
    Word x = 0, y = 0;
    bool access() const { return active && ((op >= LDW && op <= LRW) || (op >= STW && op <= SCW)); }
    Word finish(CacheReply r) const {
        switch (op) {
        case LDW:
        case LDH:
        case LRW:
            return r.data;
        case SCW:
            return r.failed;
        case SHADD:
            return x + y;
        case ROTXOR:
            return x ^ y;
        case MUL16:
            return x * y;
        case SRLV:
            return x >> (y % 32);
        default:
            return x;
        }
    }
};

struct Core {
    FrontEnd fetch;
    Prediction decode;
    Execute ex;
    MemoryStage mem, wb;
    Queue<Access, 2> requests;
    bool memSent = false, divSent = false, done = false;
    Word regs[16]{}, retired = 0, issued = 0;

    void retire(int c, Word now, Word target, Results &out) {
        if (!wb.active) return;
        if (wb.dst) regs[wb.dst] = wb.x;
        done = ++retired == target;
        if (retired % Interval == 0) {
            Crc snapshot;
            for (int j = 1; j <= 14; ++j)
                snapshot.put(regs[j]);
            snapshot.put(wb.next);
            out.append(c, now, snapshot.value());
        }
        wb.active = false;
    }

    void clock(int c, Word now, const Image &img, CacheReply response, Quotient div, Division &submit,
               Results &out) {
        if (done) return;
        retire(c, now, img.target, out);
        // No other consumer can use the MEM slot until the reply arrives.
        bool offer = mem.access() && !memSent;
        bool accepted = offer && requests.room();
        int address = mem.x & ((mem.op == LDH || mem.op == STH) ? 0xfffe : 0xfffc);
        requests.clock(response.accepted, offer, {mem.op, address, mem.y});
        if (mem.access() && !(memSent && response.valid)) {
            memSent |= accepted;
            return;
        }
        memSent = false;
        if (mem.active) {
            wb = mem;
            wb.x = mem.finish(response);
            mem.active = false;
        }
        if (ex.pred.active && (ex.op == DIVU || ex.op == REMU)) {
            if (!divSent) submit = {true, ex.op == REMU, ex.a, ex.b};
            if (!divSent || !div.valid) {
                divSent = true;
                return;
            }
        }
        divSent = false;

        // Snapshot fetch before training. Each bypass chooses the youngest
        // older producer. Retirement above implements writeback-to-ID.
        Instruction ins(img.code[c][decode.pc]);
        auto predicted = fetch.predict(decode.active && ins.conditional() && !decode.known);
        Word value = ex.value(div.data);
        auto read = [&](int reg) -> Word {
            if (reg == 0) return 0;
            if (reg == 15) return c;
            if (ex.pred.active && ex.dst == reg) return value;
            if (wb.active && wb.dst == reg) return wb.x;
            return regs[reg];
        };
        Execute incoming{decode, ins.op, ins.dst, ins.imm, read(ins.ra), read(ins.rb)};
        bool hazard = decode.active && ex.pred.active && ex.late() && ex.dst &&
                      (ins.ra == ex.dst || ins.rb == ex.dst);
        if (ex.pred.active) {
            bool taken = ex.taken();
            int next = taken ? ((ex.op == RET ? int(ex.a) : ex.imm) & 1023) : (ex.pred.pc + 1) % 1024;
            bool wrong = taken != ex.pred.taken || next != ex.pred.next;
            fetch.resolve(ex.pred, ex.op, taken, next, wrong);
            mem = {true, ex.op, ex.dst, next, value, ex.op == MUL16 ? ex.b & 65535 : ex.b};
            ex.pred.active = false;
            if (wrong) {
                decode.active = false;
                return;
            }
        }
        if (hazard) return;
        if (decode.active && issued < img.target) {
            ++issued;
            ex = incoming;
            if (ins.op == 63) out.fault = true;
        }
        decode.active = false;
        if (issued < img.target) {
            decode = predicted;
            fetch.accept(predicted);
        }
    }
};
} // namespace vp
