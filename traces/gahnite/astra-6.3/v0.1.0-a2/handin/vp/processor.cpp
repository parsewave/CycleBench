#include "timing.h"
#include <memory>

namespace tex {
namespace {

// An operation owns its ROB entry until retirement. The execution units
// and sampler carry pointers to this entry so completion can be unordered.
struct Op {
    unsigned tag = 0;
    Word value = 0;
    int dest = 0;
    int done = 0;
    bool pack = false;
};

struct Pending {
    Op* op = nullptr;
    int due = 0, first = 0;
    bool ready(int d) const { return op && due <= d; }
};

struct Shader {
    int id, pc = 0, last = 0;
    Device& dev;
    Sampler& tex;
    Word r[16]{};
    Quad q[8]{};
    Gradient g;
    Op rob[16]{};
    int head = 0, size = 0;
    unsigned busy = 0, qbusy = 0, lanes[8]{};
    Op *execute = nullptr, *texture = nullptr, *writeback = nullptr;
    // Pending multiply results, including those held for the write port.
    // The retirement window bounds the number that can exist at once.
    std::array<Pending, 16> mul{};
    Pending lod, reduce;
    std::deque<Pending> vector;
    int vecFree = 0, readUntil[8]{};
    int srcA = 0, srcB = 0;
    Op* running = nullptr;
    Pending response;
    Op* slot[6]{};
    Sample launch[2]{};
    int spacing = 0;
    bool halted = false, flush = false;
    Shader(int i, Device& dv, Sampler& tx) : id(i), dev(dv), tex(tx) {}
    void retire(int d);
    void tick(int d);
    void issue(Word inst, int d, const Op* prior, const Op* incoming);
    void advanceVector(int d);
    void completeScalar(Pending& result, int d);
    bool finished() const { return halted && size == 0; }
};

void Shader::retire(int d) {
    auto& h = dev.digest[id];
    auto hash = [&](unsigned byte) { h = (h ^ (byte & 255)) * 0x01000193u; };
    Op& op = rob[head];
    hash(op.tag);
    for (int i = 0; i < 32; i += 8) hash(op.value >> i);
    head = (head + 1) & 15;
    --size;
    int count = ++dev.count[id];
    if (count % 128 == 0) {
        if (dev.ncheck == 1024) dev.status |= 8;
        else {
            auto rec = dev.records + dev.ncheck++ * 3;
            rec[0] = (id << 16) | (count / 128 - 1);
            rec[1] = d - last;
            rec[2] = h;
            last = d;
        }
    }
}
// Decode sees the scoreboard from the start of the clock. Values can be
// calculated immediately because the texture and mapping are immutable.
// The scoreboards delay consumers, and only retire() can expose a result.
void Shader::issue(Word inst, int d, const Op* prior, const Op* incoming) {
    int op = inst >> 26, rd = (inst >> 22) & 15, ra = (inst >> 18) & 15, rb = (inst >> 14) & 15;
    bool branch = op >= 11 && op <= 14, alu = op <= 8, pack = op == 15, vec = op >= 16 && op <= 18;
    bool sample = op == 20 || op == 21, quad = pack || vec || op == 21;
    bool src1 = op <= 7 || (op >= 9 && op <= 13) || pack || sample;
    bool src2 = op <= 4 || (op >= 9 && op <= 13) || pack;
    // A reply already at the shader no longer needs sampler priority.
    // The register itself remains busy through scalar writeback.
    unsigned waiting = 0;
    for (auto ptr : slot) {
        if (ptr && ptr != incoming && ptr != response.op && !(ptr->tag & 128) && ptr->dest)
            waiting |= 1u << ptr->dest;
    }
    unsigned operands = (src1 ? (1u << ra) : 0u) | (src2 ? (1u << rb) : 0u);
    if (!quad) operands |= 1u << rd;
    auto vectorBlocked = [&](int reg) {
        return (qbusy & (1u << reg)) && !(lanes[reg] & 1);
    };
    bool needLane = ((vec || op == 19) && vectorBlocked(ra)) || (vec && vectorBlocked(rb));
    tex.pressure[id] = (operands & waiting) || (quad && (qbusy & (1u << rd))) ||
                       needLane || (op == 22 && (waiting || qbusy));

    if (busy & operands) return;
    if (quad && ((qbusy >> rd & 1) || readUntil[rd] > d)) return;
    if (op == 9 || op == 10) {
        if (rd && ((prior && prior->dest == rd) || (texture && texture->dest == rd))) return;
    }
    if (lod.op && (op == 10 || sample)) return;
    if (op == 19 && reduce.op) return;
    if ((vec || op == 19) && (d < vecFree || needLane)) return;
    int tag = 0;
    while (tag < 6 && slot[tag]) ++tag;
    if (sample && (spacing > d || tag == 6 || !tex.accept(id))) return;
    if (op >= 22) {
        if (lod.op || reduce.op || qbusy) return;
        for (const auto& m : mul) if (m.op) return;
        for (auto ptr : slot) if (ptr) return;
        if (op == 23) { halted = true; return; }
    }
    auto item = &rob[(head + size++) & 15];
    *item = {};
    item->dest = rd;
    Word a = r[ra], b = r[rb], v = 0;
    Quad w = 0;
    int next = (pc + 1) & 1023;
    int delay = 1;
    if (alu) {
        int sh = (inst >> 6) & 31;
        switch (op) {
        case 0: v = a + b; break;
        case 1: v = a - b; break;
        case 2: v = a & b; break;
        case 3: v = a | b; break;
        case 4: v = a ^ b; break;
        case 5: v = a + (((inst >> 6) & 4095) ^ 2048) - 2048; break;
        case 6: v = a << sh; break;
        case 7: v = a >> sh; break;
        case 8: v = (inst << 10) & 0xffff0000u; break;
        }
        execute = item;
    } else if (op == 9) {
        v = a * b;
        for (auto& m : mul) if (!m.op) { m = {item, d + 3}; break; }
    } else if (op == 10) {
        v = g.update(a, b);
        lod = {item, d + 2};
    } else if (branch) {
        // Target arithmetic wraps in the 10-bit instruction address space.
        flush = op == 14 || (op == 11 ? a == b : op == 12 ? a != b : a < b);
        if (flush) next = op == 14 ? inst & 1023 : (pc + int((inst >> 4) & 1023)) & 1023;
        item->value = (flush ? 1024 : 0) | next;
    } else if (pack) {
        w = Quad(b) << 32 | a;
        item->pack = true;
    } else if (vec || op == 19) {
        vecFree = d + 5;
        srcA = ra;
        srcB = vec ? rb : ra;
        running = item;
        readUntil[ra] = vecFree;
        if (vec) {
            readUntil[rb] = vecFree;
            for (int i = 0; i < 64; i += 16) {
                Word x = (q[ra] >> i) & 65535, y = (q[rb] >> i) & 65535;
                Word z = op == 16 ? x + y : x * y + (op == 18 ? Word(q[rd] >> i) : 0);
                w |= Quad(z & 65535) << i;
            }
            delay = op == 16 ? 5 : 6;
        } else {
            v = ((q[ra] + (q[ra] >> 16)) & 65535) | (((q[ra] >> 32) ^ (q[ra] >> 48)) << 16);
            reduce = {item, d + 6};
        }
    } else if (sample) {
        Sample s{};
        s.tag = tag;
        s.stream = id;
        w = s.evaluate(dev.cfg, g, inst, a);
        v = Word(w);
        launch[0] = s;
        slot[tag] = item;
        spacing = d + 2;
    }
    if (quad) {
        q[rd] = w;
        item->tag = 0xc0 | rd;
        item->value = Word(w) ^ Word(w >> 32);
        qbusy |= 1 << rd;
        lanes[rd] = 0;
        if (!sample) vector.push_back({item, d + delay, d + delay - 3});
    } else if (!branch && rd) {
        r[rd] = v;
        item->tag = 0x40 | rd;
        item->value = v;
        if (!alu) busy |= 1 << rd;
    }
    if (branch || op == 22) item->done = d + 1;
    pc = next;
}

// The single vector read port advances one lane per clock. If a
// returning quad has produced only a prefix, hold the consumer in place.
void Shader::advanceVector(int d) {
    if (running && d < vecFree) {
        int lane = d + 4 - vecFree;
        auto late = [&](int reg) {
            return (qbusy >> reg & 1) && (running->tag != (0xc0u | reg)) && !(lanes[reg] >> lane & 1);
        };
        if (late(srcA) || late(srcB)) {
            ++vecFree;
            readUntil[srcA] = readUntil[srcB] = vecFree;
            if (reduce.op == running) ++reduce.due;
            for (auto& qop : vector) if (qop.op == running) ++qop.due;
        }
    }
}

void Shader::completeScalar(Pending& result, int d) {
    auto op = result.op;
    op->done = d;
    busy &= ~(1u << op->dest);
    result = {};
}

void Shader::tick(int d) {
    if (finished()) return;
    bool pop = size && rob[head].done && rob[head].done < d;
    advanceVector(d);

    auto& replies = tex.returns[id];
    bool reply = !replies.empty() && replies.front().time <= d;
    Op* samp = reply ? slot[replies.front().tag] : nullptr;
    bool scalar = samp && !(samp->tag & 128);

    // Arithmetic in the fixed pipeline can stall at WB. The other units
    // hold pending results and share the same scalar register write port.
    Pending* special = nullptr;
    for (auto& m : mul) {
        if (m.ready(d) && (!special || m.due < special->due)) special = &m;
    }
    if (!special && lod.ready(d)) special = &lod;
    if (reduce.ready(d)) special = &reduce;
    // Sample writeback takes the port ahead of a coincident reduction.
    // A displaced arithmetic result remains in its unit until granted.
    Op* writer = response.op ? response.op : special ? special->op : nullptr;
    bool stall = writer && writer->dest && writeback && writeback->dest;

    tex.pressure[id] = false;
    if (!stall) {
        if (launch[1].n) tex.issue(d, launch[1]);
        launch[1] = launch[0];
        launch[0].n = 0;

        auto prior = execute;
        execute = nullptr;
        if (flush) flush = false;
        else if (!halted && size < 16) issue(dev.imem[id][pc], d, prior, samp);

        if (writeback) writeback->done = d;
        writeback = texture;
        texture = prior;
    } else {
        // The instruction in EX has not entered its functional unit yet.
        for (auto& m : mul) if (m.op && m.due == d + 2) ++m.due;
        if (lod.op && lod.due == d + 1) ++lod.due;
        for (auto& qop : vector) if (qop.op->pack && qop.due == d) ++qop.due;
    }
    if (pop) retire(d);

    if (response.op) {
        for (auto& sl : slot) if (sl == response.op) sl = nullptr;
        completeScalar(response, d);
    } else if (special) {
        // A discarded r0 result needs no register port.
        auto drain = [&](Pending& p) {
            if (&p != special && p.ready(d) && (!p.op->dest || !special->op->dest))
                completeScalar(p, d);
        };
        for (auto& m : mul) drain(m);
        drain(lod);
        drain(reduce);
        completeScalar(*special, d);
    }

    if (samp) {
        auto rr = replies.front();
        replies.pop_front();
        if (scalar) {
            response = {samp, d + 1};
        } else {
            lanes[samp->dest] |= 1u << rr.lane;
            if (rr.lane == 3) {
                slot[rr.tag] = nullptr;
                samp->done = d;
                qbusy &= ~(1u << samp->dest);
            }
        }
    }
    for (auto it = vector.begin(); it != vector.end(); ) {
        auto ptr = it->op;
        // The first vector lane has already been accepted at issue.
        // A stall reading a later lane delays completion independently.
        if (!ptr->pack && it->first <= d) lanes[ptr->dest] |= 1;
        if (it->ready(d)) {
            ptr->done = d;
            qbusy &= ~(1 << ptr->dest);
            it = vector.erase(it);
        } else ++it;
    }
}
} // namespace

void Device::reset() {
    count[0] = count[1] = 0;
    digest[0] = digest[1] = 0x811c9dc5;
    ncheck = status = 0;
    std::fill_n(records, 3072, 0u);
}

void Device::run() {
    reset();
    auto sampler = std::make_unique<Sampler>(cfg);
    Shader a(0, *this, *sampler), b(1, *this, *sampler);
    // The sampler consumes pressure and launches registered by the two
    // shaders on the preceding edge. Shader order breaks checkpoint ties.
    for (int cycle = 1; cycle <= limit; ++cycle) {
        sampler->tick(cycle);
        a.tick(cycle);
        b.tick(cycle);
        if ((status & 8) || (a.finished() && b.finished())) break;
        if (cycle == limit) status |= 4;
    }
    status |= 2;
}
}
