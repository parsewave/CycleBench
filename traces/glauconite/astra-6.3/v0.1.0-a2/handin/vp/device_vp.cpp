#include "device_vp.h"
#include <algorithm>
#include <deque>
#include <memory>

namespace {
using Word = std::uint32_t;
using Ram = std::array<Word, 16384>;

enum Op {
    ADD, SUB, AND, OR, XOR, SLT, SHADD, ROTXOR, MUL16, SRLV, DIVU, REMU,
    ADDI, LDW, LDH, LRW, LUI, STW, STH, FENCE, SCW, BEQ, BNE, BLTU, JMP, CALL, RET
};

Word crc(const Word *words, int n) {
    Word sum = ~0u;
    for (int i = 0; i < n; ++i) {
        sum ^= words[i];
        for (int bit = 0; bit < 32; ++bit)
            sum = (sum >> 1) ^ ((sum & 1) ? 0xedb88320u : 0u);
    }
    return ~sum;
}

struct Predictor {
    struct Target { int pc = -1, dest = 0; };
    Target btb[16];
    int bimodal[64], global[256], chooser[64];
    int history = 0, top = 0, depth = 0, stack[4]{};
    Predictor() {
        std::fill_n(bimodal, 64, 1);
        std::fill_n(global, 256, 1);
        std::fill_n(chooser, 64, 2);
    }
    static void update(int& value, bool up) {
        value = std::clamp(value + (up ? 1 : -1), 0, 3);
    }
    // Predict on the correct path. Redirected work has no surviving state.
    bool resolve(int pc, int op, bool taken, int target) {
        auto& entry = btb[pc & 15];
        bool hit = entry.pc == pc;
        bool prediction = hit;
        int dest = entry.dest;
        if (op <= BLTU) {
            int& b = bimodal[pc & 63];
            int& g = global[(pc & 255) ^ history];
            int& c = chooser[history & 63];
            bool pb = b >= 2, pg = g >= 2;
            prediction = hit && (c >= 2 ? pg : pb);
            if (pb != pg) update(c, pg == taken);
            update(b, taken);
            update(g, taken);
            history = ((history << 1) | taken) & 255;
        } else if (op == CALL) {
            stack[top] = (pc + 1) & 1023;
            top = (top + 1) & 3;
            depth = std::min(depth + 1, 4);
        } else if (op == RET && depth) {
            top = (top + 3) & 3;
            --depth;
            dest = stack[top];
        }
        if (taken) entry = {pc, target};
        return prediction != taken || (taken && dest != target);
    }
};

struct Instruction {
    int op, d, a, b;
    Word imm;
    explicit Instruction(Word code) {
        op = code >> 26;
        d = (code >> 22) & 15;
        a = (code >> 18) & 15;
        b = (code >> 14) & 15;
        imm = ((code & 4095u) ^ 2048u) - 2048u;
        if (op >= ADDI && op < SCW) b = 0;
        if (op == LUI) { a = 0; imm = code & 65535; }
        if (op == STW || op == STH) { b = d; d = 0; }
        if (op >= BEQ) {
            b = a;
            a = d;
            d = op == CALL ? 14 : 0;
            imm = code & 1023;
        }
    }
    bool memory() const { return (op >= LDW && op <= LRW) || (op >= STW && op <= SCW); }
    bool late() const { return memory() || (op >= SHADD && op <= SRLV); }
};

struct Core {
    Predictor predict;
    Word reg[16]{};
    Word count = 0, total = 0;
    int pc = 0, ready = 0, dep = 0, divCost = 0, credit = 0;
    int memTick = -1;
    Word address = 0, operand = 0;
    std::array<Word, 32> duration{}, digest{};
    Word snapshot() const {
        Word state[15];
        std::copy_n(reg+1, 14, state);
        state[14] = pc;
        return crc(state, 15);
    }
    void finish(const Instruction& ins, int t, Word result, Word cap) {
        const int op = ins.op;
        int penalty = 0, next = (pc + 1) & 1023;
        if (op >= BEQ) {
            Word x = reg[ins.a], y = reg[ins.b];
            bool taken = op == BEQ ? x == y : op == BNE ? x != y : op == BLTU ? x < y : true;
            int dest = op == RET ? (x & 1023) : ins.imm;
            if (predict.resolve(pc, op, taken, dest)) penalty = 2;
            if (op == CALL) result = next;
            if (taken) next = dest;
        }
        pc = next;
        dep = 0;
        if (ins.d > 0 && ins.d < 15) {
            reg[ins.d] = result;
            if (ins.late()) dep = ins.d;
        }
        ready = t + 1 + penalty;
        ++count;
        if ((count & 127) == 0 && Word(t+5) <= cap) {
            int k = (count >> 7) - 1;
            duration[k] = t+5-total;
            digest[k] = snapshot();
            total = t+5;
        }
    }
    Word alu(const Instruction& ins) const {
        Word x = reg[ins.a], y = reg[ins.b];
        switch (ins.op) {
        case ADD: return x + y;
        case SUB: return x - y;
        case AND: return x & y;
        case OR: return x | y;
        case XOR: return x ^ y;
        case SLT: return (x ^ 0x80000000u) < (y ^ 0x80000000u);
        case SHADD: return (x << 2) + y;
        case ROTXOR: return ((x >> 7) | (x << 25)) ^ y;
        case MUL16: return (x & 65535u) * (y & 65535u);
        case SRLV: return x >> (y & 31);
        case DIVU: return y ? x / y : ~0u;
        case REMU: return y ? x % y : x;
        case ADDI: return x + ins.imm;
        case LUI: return ins.imm << 16;
        default: return 0;
        }
    }
};

struct Divider {
    int available = 0, cursor = 1;
    void tick(int t, Core *cores, const std::array<std::array<Word,1024>,3>& code, Word cap) {
        if (t < available) {
            for (int i = 0; i < 3; ++i)
                if (cores[i].divCost) cores[i].credit = std::min(63, cores[i].credit+1);
            return;
        }
        int best = -1;
        for (int k = 0; k < 3; ++k) {
            int i = (cursor+k)%3;
            if (cores[i].divCost && (best < 0 || cores[i].credit > cores[best].credit)) best = i;
        }
        if (best < 0) return;
        Core& q = cores[best];
        cursor = (best + 1) % 3;
        available = t + q.divCost;
        q.credit = std::max(0, q.credit - q.divCost + 1);
        q.divCost = 0;
        Instruction ins(code[best][q.pc]);
        q.finish(ins, available, q.alu(ins), cap);
    }
};

// Memory ticks are relative to the first possible private-cache lookup.
// RAM contains the latest coherent version of each word. Ownership, dirty
// state and writebacks decide when that version can be observed or replaced.
struct Memory {
    Ram ram;
    enum Mode { Read, Reserve, Write, Conditional, Prefetch, Register, Clear };
    enum State { Invalid, Shared, Exclusive, Modified };
    struct Line {
        int tag = -1, rrpv = 3;
        State state = Invalid;
        bool prefetched = false;
    };
    struct Store {
        Word addr, data, mask;
    };
    struct Stream {
        int line = -1, stride = 0, confidence = 0, age = 0;
    };
    struct Private {
        Line ways[16][4];
        std::deque<Store> stores;
        Stream streams[4];
        int miss = -1, prefetch = -1, predicted = -1;
        int reserved = -1, failures = 0, retry = 0;
        int victim = -1, victimUntil = 0;
        bool busy = false, urgent = false, denied = false, drainFill = false;
        int issued = 0, used = 0, cooldown = 0;
        bool degreeTwo = false;
        int second = -1, pfLine = -1;
        int granted = -1;
        int merged = -1, pfFilled = -1, lrFilled = -1, snoopHold = -1;
        bool posted = false;
        Line *find(int line) {
            for (auto& w : ways[line & 15])
                if (w.tag == line && w.state != Invalid) return &w;
            return nullptr;
        }
    } pc[3];
    struct DirectoryLine {
        int tag = -1, rrpv = 3;
        int owner = -1, sharers = 0;
        bool dirty = false, reference = false;
    } shared[64][4];
    struct Request {
        int core, line, ready;
        Mode mode;
    };
    struct Record {
        int line = -1, core = 0, start = 0;
        int snoop = 0, ack = 0, ready = 0, dram = -1;
        Mode mode = Read;
        bool denied = false, marked = false;
        DirectoryLine *way = nullptr;
    } records[4];
    struct Message {
        int core, line, arrival;
        Mode mode;
        int record;
        State state;
    };
    struct Bank { int row = -1, ready = 0, debt = 0; } banks[4];
    std::deque<Request> incoming[3], pending;
    std::deque<Message> link;
    int netCursor = 0, bankCursor = 0, dataReady = 0;
    int credit[3]{}, reservation[3] = {-1,-1,-1};
    int broken[3]{}, lease[3]{};
    int now = 0, scrub = 0, due = 0, patrol = 0, selector = 512, bimodal = 0;
    int wbReady = 0;
    std::deque<int> wb;
    explicit Memory(const Ram& data) : ram(data) {}

    static Store store(Word addr, Word y, bool half) {
        int shift = (addr & 2) * 8;
        Word mask = half ? 65535u << shift : ~0u;
        return {addr & 0xfffc, (y << shift) & mask, mask};
    }
    void commit(Store entry) {
        auto& word = ram[entry.addr >> 2];
        word = (word & ~entry.mask) | entry.data;
    }
    void drop(int i, int line) {
        if (pc[i].reserved == line) pc[i].reserved = -1;
        if (reservation[i] == line) {
            broken[i] = std::min(broken[i]+1,15);
            reservation[i] = -1;
        }
    }
    void invalidate(int i, int line) {
        if (auto w = pc[i].find(line)) w->state = Invalid;
        drop(i,line);
    }
    void install(int i, int line, State state, bool pf) {
        auto& p = pc[i];
        auto& set = p.ways[line & 15];
        auto w = p.find(line);
        if (!w) for (auto& v : set) if (v.state == Invalid) { w = &v; break; }
        while (!w) {
            for (auto& v : set) if (v.rrpv == 3) { w = &v; break; }
            if (!w) for (auto& v : set) ++v.rrpv;
        }
        if (w->tag != line && w->state != Invalid) {
            drop(i,w->tag);
            if (w->state == Modified) {
                p.victim = w->tag;
                p.victimUntil = now+9;
            }
        }
        *w = {line, pf ? 3 : 2, state, pf};
    }
    void train(int i, int line) {
        auto& p = pc[i];
        Stream *match = nullptr;
        int best = 9;
        for (auto& s : p.streams) {
            int delta = line-s.line;
            if (s.line < 0 || !delta || delta < -7 || delta > 7) continue;
            int score = s.stride == delta ? 0 : std::abs(delta);
            if (score < best) { best = score; match = &s; }
        }
        if (!match) {
            match = &p.streams[0];
            for (auto& s : p.streams) {
                if (s.line < 0) { match = &s; break; }
                if (s.age > match->age) match = &s;
            }
            *match = Stream{};
        } else {
            int delta = line-match->line;
            match->confidence = delta == match->stride ? std::min(3,match->confidence+1) : 1;
            match->stride = delta;
            if (match->confidence >= 2 && now >= p.cooldown) {
                int next = line+delta;
                if (next >= 0 && next < 4096 && !p.find(next) && next != p.prefetch) {
                    p.predicted = next;
                    int extra = next+delta;
                    p.second = p.degreeTwo && extra >= 0 && extra < 4096 ? extra : -1;
                }
            }
        }
        for (auto& s : p.streams) s.age = std::min(s.age+1,3);
        match->line = line;
        match->age = 0;
    }
    void request(int i, int line, Mode mode) {
        auto& p = pc[i];
        if (mode == Prefetch) {
            p.prefetch = line;
            if (++p.issued == 16) {
                p.degreeTwo = p.used >= 12;
                if (p.used < 4) p.cooldown = now+31;
                p.used = p.issued = 0;
            }
        } else {
            p.miss = line;
            if (mode == Read || (mode == Write && !p.find(line))) train(i,line);
        }
        incoming[i].push_back({i,line,now,mode});
    }
    // A line stays pinned until its response has left the directory.
    bool pinned(const DirectoryLine& w) const {
        for (const auto& m : records) if (m.line >= 0 && m.way == &w) return true;
        return false;
    }
    DirectoryLine *lookup(int line) {
        for (auto& w : shared[line & 63]) if (w.tag == line) return &w;
        return nullptr;
    }
    DirectoryLine *victim(int line) {
        auto& set = shared[line & 63];
        for (auto& w : set) if (w.tag < 0) return &w;
        for (int step=0; step<4; ++step) {
            for (auto& w : set) if (!pinned(w) && w.rrpv == 3) return &w;
            for (auto& w : set) if (!pinned(w)) ++w.rrpv;
        }
        return nullptr;
    }
    bool writer(Mode m) const { return m == Write || m == Conditional; }
    void allocate() {
        Record *free = nullptr;
        int space = 0;
        for (auto& m : records) if (m.line < 0) { if (!free) free = &m; ++space; }
        if (!free) return;
        int best = -1, priority = -1;
        for (unsigned j=0; j<pending.size(); ++j) {
            auto& q = pending[j];
            if (q.ready > now || (q.mode == Prefetch && (space < 2 || wb.size() >= 3))) continue;
            bool blocked = false;
            for (auto& m : records) if (m.line == q.line && !m.denied) blocked = true;
            
            if (writer(q.mode)) for (int k=0; k<3; ++k)
                if (k != q.core && reservation[k] == q.line && lease[k] > now) blocked = true;
            if (blocked) continue;
            int tier = q.mode >= Register ? 4 : q.mode == Conditional ? 3 : q.mode == Write ? 2 : q.mode == Prefetch ? 0 : 1;
            int age = std::min(31, now-q.ready);
            int score = tier*128 + age + credit[q.core];
            if (score > priority) { best = j; priority = score; }
        }
        if (best < 0) return;
        Request q = pending[best];
        if (q.mode == Clear) {
            if (reservation[q.core] == q.line) reservation[q.core] = -1;
            pending.erase(pending.begin()+best);
            return;
        }
        if (q.mode == Register) {
            if (pc[q.core].reserved == q.line) {
                reservation[q.core] = q.line;
                if (broken[q.core] >= 3) lease[q.core] = now+16;
            }
            pending.erase(pending.begin()+best);
            return;
        }
        auto w = lookup(q.line);
        bool cold = !w;
        if (!w) w = victim(q.line);
        if (!w || (cold && w->dirty && wb.size() >= 4)) return;
        pending.erase(pending.begin()+best);
        int i = q.core;
        credit[i] = std::max(0,credit[i]-(cold ? 8 : 3));
        auto& m = *free;
        m = Record{};
        m.core = i;
        m.line = q.line;
        m.start = now;
        m.mode = q.mode;
        m.way = w;
        m.ready = now+3;
        if (q.mode == Conditional && reservation[i] != q.line) {
            m.denied = true;
            m.ready = now+1;
            return;
        }
        if (cold) {
            if (w->tag >= 0) {
                for (int k=0; k<3; ++k) invalidate(k,w->tag);
                if (w->dirty) wb.push_back(w->tag);
            }
            int set = q.line & 63;
            if (set%16 == 0) selector = std::min(1023,selector+1);
            if (set%16 == 1) selector = std::max(0,selector-1);
            bool useBip = set%16 == 1 || (set%16 != 0 && selector > 511);
            *w = DirectoryLine{};
            w->tag = q.line;
            w->rrpv = useBip && (++bimodal & 31) ? 3 : 2;
            m.dram = now;
        } else {
            w->rrpv = 0;
            if (writer(q.mode)) m.snoop = w->sharers & ~(1<<i);
            else if (w->owner >= 0 && w->owner != i) m.snoop = 1<<w->owner;
        }
        w->reference = true;
        if (writer(q.mode)) {
            for (int k=0; k<3; ++k) if (k != i && reservation[k] == q.line) {
                reservation[k] = -1;
                broken[k] = std::min(15,broken[k]+1);
            }
        }
    }
    // Schedule one bank command, including refresh. An activation or a
    // precharge holds its bank for five ticks. Transfers occupy four ticks.
    void controller() {
        if (now >= 120 && (now-120)%128 == 0) ++banks[((now-120)/128)&3].debt;
        for (auto& b : banks) if (b.debt && b.ready < now) {
            bool waiting = false;
            for (auto& m : records) if (m.line >= 0 && m.dram >= 0 && m.dram < now && &banks[m.line&3] == &b) waiting = true;
            if (waiting && b.debt < 3) continue;
            b.ready = now + (b.row == -1 ? 13 : 18);
            b.row = -1;
            --b.debt;
            break;
        }
        bool marked = false;
        for (auto& m : records) if (m.line >= 0 && m.dram >= 0 && m.marked) marked = true;
        if (!marked) {
            for (auto& m : records) if (m.line >= 0 && m.dram >= 0) m.marked = true;
        }
        Record *best = nullptr;
        int key = -1;
        for (auto& m : records) if (m.line >= 0 && m.dram >= 0 && m.dram <= now) {
            int k = m.line & 3;
            auto& b = banks[k];
            bool hit = b.row == m.line/64;
            if (b.ready > now || (hit && dataReady > now)) continue;
            if (!hit && b.row >= 0) {
                bool waiting = false;
                for (auto& other : records)
                    if (other.line >= 0 && other.dram >= 0 && (other.line&3) == k && other.line/64 == b.row)
                        waiting = true;
                if (waiting) continue;
            }
            int score = (m.marked ? 1000 : 0) + (hit ? 100 : 0) + 10 - ((k - bankCursor + 4)&3);
            if (score > key) { best = &m; key = score; }
        }
        int addr = -1;
        if (best) addr = best->line;
        if (!wb.empty() && wbReady <= now && (!best || wb.size() == 4)) {
            auto& b = banks[wb.front() & 3];
            if (b.ready <= now && (b.row != wb.front()/64 || dataReady <= now)) {
                addr = wb.front();
                best = nullptr;
            }
        }
        if (addr < 0) return;
        int k = addr & 3;
        auto& b = banks[k];
        bankCursor = (k+1)&3;
        if (b.row < 0) {
            b.row = addr/64;
            b.ready = now+5;
        } else if (b.row != addr/64) {
            b.row = -1;
            b.ready = now+5;
        } else {
            b.ready = dataReady = now+4;
            if (best) {
                best->dram = -1;
                best->ready = now+12;
            } else {
                wb.pop_front();
                wbReady = now+4;
            }
        }
    }
    void directory(bool ack) {
        bool dataPort = ack;
        bool sent = false;
        bool forwarded = false;
        Record *finished = nullptr;
        for (int j=0; j<4; ++j) {
            auto& m = records[j];
            if (m.line < 0 || m.dram >= 0) continue;
            if (m.ready == now+1 && now-m.start >= 10) dataPort = true;
            if (now < m.ready) continue;
            if (m.snoop) {
                if (forwarded) continue;
                forwarded = true;
                int i = __builtin_ctz(m.snoop);
                m.snoop &= ~(1<<i);
                m.ack |= 1<<i;
                link.push_back({i,m.line,now+2,m.mode,j,Invalid});
            } else {
                if (sent || m.ack) continue;
                sent = true;
                auto& w = *m.way;
                int i = m.core;
                State state = Shared;
                if (m.denied) state = Invalid;
                else if (writer(m.mode)) {
                    state = Modified;
                    w.owner = i;
                    w.sharers = 1<<i;
                    w.dirty = true;
                } else {
                    if (!w.sharers && m.mode != Prefetch) {
                        state = Exclusive;
                        w.owner = i;
                    } else w.owner = -1;
                    w.sharers |= 1<<i;
                }
                link.push_back({i,m.line,now+2,m.mode,-1,state});
                if (m.mode == Reserve) {
                    reservation[i] = m.line;
                    if (broken[i] >= 3) lease[i] = now+16;
                }
                finished = &m;
            }
        }
        if (now >= 59 && (now-59)%64 == 0) due = std::min(7,due+1);
        bool idle = true;
        for (auto& m : records) if (m.line >= 0 && !m.denied) idle = false;
        for (auto& q : pending) if (q.ready <= now) idle = false;
        bool service = due && (idle || due >= 3) && !scrub;
        if (scrub && !dataPort) {
            if (!--scrub) {
                auto& w = shared[patrol & 63][(patrol >> 6)&3];
                if (w.tag >= 0 && !pinned(w)) {
                    if (!w.reference) w.rrpv = std::min(w.rrpv+1,3);
                    w.reference = false;
                }
                ++patrol;
            }
            dataPort = true;
        }
        if (service) { --due; scrub = 2; }
        if (!dataPort) allocate();
        if (finished) finished->line = -1;
    }
    std::deque<Message> acks;
    void tick(int t) {
        now = t-2;
        if (now < 0) return;
        for (auto& p : pc) {
            p.busy = (p.pfFilled == now && p.merged < 0) || p.snoopHold == now;
            if (p.pfFilled == now) p.merged = -1;
            p.posted = p.snoopHold == now;
            if (p.stores.size() >= 4) p.urgent = true;
            if (p.stores.size() <= 1) p.urgent = false;
        }
        while (!link.empty() && link.front().arrival <= now) {
            Message msg = link.front();
            link.pop_front();
            int i = msg.core;
            auto& p = pc[i];
            p.busy = msg.mode != Prefetch;
            p.posted = true;
            if (msg.record >= 0) {
                auto line = p.find(msg.line);
                bool dirty = line && line->state == Modified;
                if (dirty) p.snoopHold = now+1;
                if (writer(msg.mode)) invalidate(i,msg.line);
                else if (auto w = p.find(msg.line)) w->state = Shared;
                msg.arrival = now+2;
                for (auto& q : pending) if (!dirty && q.core == i && q.ready == now+2) msg.arrival = now+3;
                netCursor = (i+1)%3;
                acks.push_back(msg);
            } else {
                if (msg.state != Invalid) install(i,msg.line,msg.state,msg.mode == Prefetch);
                else p.denied = true;
                if (msg.mode == Reserve) p.lrFilled = msg.line;
                if (msg.mode == Conditional && msg.state != Invalid) p.granted = msg.line;
                if (msg.mode == Write) { p.drainFill = true; p.busy = true; p.posted = true; }
                if (msg.mode == Prefetch) { p.pfFilled = now+1; p.pfLine = msg.line; }
                if (msg.mode == Prefetch) p.prefetch = -1;
                else p.miss = -1;
            }
        }
        bool ack = false;
        if (!acks.empty() && acks.front().arrival <= now) {
            auto msg = acks.front();
            acks.pop_front();
            auto& m = records[msg.record];
            m.ack &= ~(1<<msg.core);
            m.ready = now+1;
            ack = true;
        }
        directory(ack);
        controller();
        for (int i=0; i<3; ++i) if (!pc[i].busy && (pc[i].urgent || pc[i].drainFill) && pc[i].miss < 0) {
            bool filling = pc[i].drainFill;
            pc[i].drainFill = false;
            drain(i);
            pc[i].posted = !filling;
        }
    }
    void route() {
        if (now < 0) return;
        for (int i=0; i<3; ++i) {
            auto& p = pc[i];
            if (!p.busy) drain(i);
            if (p.predicted < 0 && p.second >= 0 && p.prefetch < 0 && p.pfFilled+2 <= now) {
                p.predicted = p.second;
                p.second = -1;
            }
            if (p.predicted >= 0 && p.prefetch < 0 && incoming[i].empty()) {
                int line = p.predicted;
                p.predicted = -1;
                if (line != p.miss && !p.find(line)) request(i,line,Prefetch);
            }
        }
        for (int j=0; j<3; ++j) {
            int i = (netCursor+j)%3;
            if (incoming[i].empty() || pending.size() >= 8) continue;
            auto q = incoming[i].front();
            incoming[i].pop_front();
            q.ready = now+3;
            pending.push_back(q);
            netCursor = (i+1)%3;
            break;
        }
    }
    void drain(int i) {
        auto& p = pc[i];
        if (p.stores.empty() || p.miss >= 0) return;
        auto e = p.stores.front();
        int line = e.addr >> 4;
        if (p.prefetch == line || (p.pfFilled == now+1 && p.pfLine == line)) return;
        auto w = p.find(line);
        p.busy = true;
        if (!w || w->state == Shared) {
            request(i,line,Write);
            return;
        }
        w->state = Modified;
        w->rrpv = 0;
        if (auto x = lookup(line)) x->dirty = true;
        commit(e);
        p.stores.pop_front();
    }
    bool access(int i, int, int op, Word addr, Word y, Word& value) {
        auto& p = pc[i];
        if ((op == LDW || op == LDH || op == LRW) && p.pfFilled == now+1 && p.pfLine == int(addr>>4)) {
            p.merged = addr >> 4;
            return false;
        }
        if (p.busy && !(p.posted && (op == STW || op == STH))) {
            if (!(p.drainFill && (op == LDW || op == LDH))) return false;
        }
        int line = addr >> 4;
        bool load = op == LDW || op == LDH;
        bool half = op == LDH || op == STH;
        if (op == STW || op == STH) {
            if (p.stores.size() >= 6) return false;
            p.stores.push_back(store(addr,y,half));
            p.busy = true;
            return true;
        }
        if (!load && (!p.stores.empty() || p.miss >= 0)) return false;
        if (op == FENCE) { if (p.prefetch >= 0 || p.pfFilled >= now || p.second >= 0) return false; p.busy = true; return true; }
        if (op == LRW && now < p.retry) return false;
        if (op == SCW && (p.denied || p.reserved != line)) {
            p.denied = false;
            p.failures = std::min(p.failures+1,15);
            p.retry = now+1+(1<<std::min(p.failures,5));
            p.reserved = reservation[i] = -1;
            value = 1;
            p.busy = true;
            return true;
        }
        int shift = (addr & 2) * 8;
        if (load) {
            Word mask = half ? 65535u << shift : ~0u;
            for (auto it=p.stores.rbegin(); it!=p.stores.rend(); ++it) {
                if (it->addr != (addr & 0xfffc) || !(it->mask & mask)) continue;
                if ((it->mask & mask) != mask) return false;
                value = (it->data & mask) >> shift;
                p.busy = true;
                return true;
            }
        }
        if (p.prefetch == line) p.merged = line;
        if (p.busy || p.miss >= 0 || p.prefetch == line) return false;
        auto w = p.find(line);
        p.busy = true;
        if (!w || (op == SCW && w->state == Shared)) {
            request(i,line,op == SCW ? Conditional : op == LRW ? Reserve : Read);
            return false;
        }
        w->rrpv = 0;
        if (w->prefetched) { ++p.used; w->prefetched = false; }
        if (op == LRW) {
            p.reserved = line;
            if (p.lrFilled != line) incoming[i].push_back({i,line,now,Register});
            p.lrFilled = -1;
        }
        if (op == SCW) {
            if (p.granted != line) incoming[i].push_back({i,line,now,Clear});
            p.granted = -1;
            commit(store(addr,y,false));
            w->state = Modified;
            p.reserved = reservation[i] = -1;
            broken[i] = p.failures = 0;
            if (auto x = lookup(line)) x->dirty = true;
            value = 0;
        } else {
            value = ram[addr >> 2];
            if (half) value = (value >> shift) & 65535;
        }
        return true;
    }
    void flush() {
        for (int t = now+3; t < 300000+4096; ++t) {
            bool empty = true;
            for (auto& p : pc) if (!p.stores.empty()) empty = false;
            if (empty) break;
            tick(t);
            route();
        }
    }
};
}

void DeviceVp::execute(sc_core::sc_time& delay) {
    Core cores[3];
    for (int i = 0; i < 3; ++i) cores[i].reg[15] = i;
    Divider divider;
    auto mem = std::make_unique<Memory>(data);
    for (int t = 0; Word(t) < cap; ++t) {
        mem->tick(t);
        bool active = false;
        for (int i = 0; i < 3; ++i) {
            auto& c = cores[i];
            if (c.count >= target) continue;
            active = true;
            if (t < c.ready || c.divCost) continue;
            Instruction ins(program[i][c.pc]);
            if (c.dep && (ins.a == c.dep || ins.b == c.dep)) {
                c.dep = 0;
                continue;
            }
            if (ins.op == DIVU || ins.op == REMU) {
                Word x = c.reg[ins.a], y = c.reg[ins.b];
                c.divCost = y == 0 || x < y ? 3 : 4 + (__builtin_clz(y)-__builtin_clz(x))/2;
            } else if (ins.memory()) {
                if (c.memTick < 0) {
                    c.address = (c.reg[ins.a] + ins.imm) & ((ins.op == LDH || ins.op == STH) ? 0xfffe : 0xfffc);
                    c.operand = c.reg[ins.b];
                    c.memTick = t+2;
                    c.ready = t+2;
                } else {
                    Word value = 0;
                    if (mem->access(i,t,ins.op,c.address,c.operand,value)) {
                        c.memTick = -1;
                        c.finish(ins,t,value,cap);
                    }
                }
            } else {
                c.finish(ins,t,c.alu(ins),cap);
            }
        }
        mem->route();
        divider.tick(t,cores,program,cap);
        if (!active) break;
    }
    records.fill(0);
    int n = 0;
    bool done = true;
    for (int i = 0; i < 3; ++i) {
        const auto& c = cores[i];
        totals[i] = c.total;
        for (unsigned k = 0; k < target/128; ++k) {
            if (!c.duration[k]) { done = false; break; }
            records[4*n] = i;
            records[4*n+1] = k;
            records[4*n+2] = c.duration[k];
            records[4*n+3] = c.digest[k];
            ++n;
        }
    }
    status = (done ? 0x10000 : 0x20000) | n;
    if (done) mem->flush();
    checksum = done ? crc(mem->ram.data(), mem->ram.size()) : 0;
    Word elapsed = done ? *std::max_element(totals.begin(), totals.end()) : cap;
    delay += sc_core::sc_time(elapsed * 10.0, sc_core::SC_NS);
}

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    socket.register_b_transport(this, &DeviceVp::transport);
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    auto addr = tx.get_address();
    auto *bytes = tx.get_data_ptr();
    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    if ((addr & 3) || !bytes) return;
    if (tx.get_byte_enable_ptr()) { tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE); return; }
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    Word value = 0;
    if (tx.is_write()) {
        for (int k=0; k<4; ++k) value |= Word(bytes[k]) << (8*k);
        if (addr < 0x3000) program[addr >> 12][(addr >> 2) & 1023] = value;
        else if (addr >= 0x10000 && addr < 0x20000) data[(addr-0x10000)/4] = value;
        else if (addr == 0x20000) target = value & 65535;
        else if (addr == 0x2000c) cap = value;
        else if (addr == 0x20004) {
            if (value & 1) {
                if (!target || target%128 || target>4096 || cap>300000) return;
                execute(delay);
            }
        } else return;
    } else if (tx.is_read()) {
        if (addr == 0x20008) value = status;
        else if (addr == 0x2000c) value = cap;
        else if (addr >= 0x20010 && addr <= 0x20018) value = totals[(addr-0x20010)/4];
        else if (addr == 0x2001c) value = checksum;
        else if (addr >= 0x30000 && addr < 0x30600) value = records[(addr-0x30000)/4];
        else return;
        for (int k=0; k<4; ++k) bytes[k] = value >> (8*k);
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
