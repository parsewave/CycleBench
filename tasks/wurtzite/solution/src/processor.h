#pragma once
#include "isa.h"

namespace vp {
struct FrontEnd {
    std::array<U, 4096> image{};
    struct Prediction { U tag = 0, to = 0; bool taken = false; };
    std::array<Prediction, 16> table{};
    std::deque<Instruction> fifo;
    U pc = 0, word = 0, lo = 0;
    bool split = false, pending = false, stale = false;

    Prediction& prediction(U at) { return table[(at >> 1) & 15]; }

    void receive() {
        U half = std::uint16_t(word >> ((pc & 2) * 8));
        if (!split && (pc & 2) && (half & 3) == 3) {
            lo = half;
            split = true;
            return;
        }
        bool compact = !split && (half & 3) != 3;
        U raw = split ? (word << 16) | lo : compact ? expand(half) : word;
        U seq = pc + (compact ? 2 : 4);
        const auto& p = prediction(pc);
        U predicted = p.taken && p.tag == pc ? p.to : seq;
        fifo.push_back({pc, raw, seq, predicted});
        pc = predicted;
        split = false;
    }

    void advance(bool issue, bool commit, const Work& w) {
        // Fetch space and request addresses are sampled before pop / flush.
        bool request = !pending && fifo.size() < 4;
        U index = ((pc >> 2) + split) & 4095;
        bool redirect = commit && (w.cause || w.sync || w.next != w.ins.pred);
        if (issue) fifo.pop_front();
        if (redirect) {
            pc = w.next;
            fifo.clear();
            split = false;
        } else if (pending && !stale) receive();
        if (request) word = image[index];
        pending = request;
        stale = request && redirect;
        if (commit && w.branch) prediction(w.ins.pc) = {w.ins.pc, w.target, w.taken};
    }
};

struct Monitor {
    U count = 0, prior = 0, crc = ~0u;
    bool overflow = false, halted = false;

    void feed(U data) {
        crc ^= data;
        for (int k = 0; k < 32; ++k)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    }

    void observe(const Work& w, U lane, U now, std::vector<Record>& out) {
        if (w.cause == 3) halted = true;
        if (w.cause) return;
        if (count == maxRetired) { overflow = true; return; }
        feed(w.ins.pc);
        feed(w.next);
        feed(w.ins.word);
        if (w.load || w.store) { feed(w.addr); feed(w.value); }
        if (++count % interval == 0) {
            U index = count / interval - 1;
            out.push_back({(index << 1) | lane, now - prior, ~crc});
            prior = now;
        }
    }
};

struct Processor {
    FrontEnd front;
    Machine machine;
    Monitor monitor;
    U x[32]{};
    std::deque<Request> stores;
    enum Phase { Issue, Memory, Arithmetic, Retire } phase = Issue;
    Work job{};
    std::optional<Work> event;
    bool held = false, waiting = false;

    struct Attempt {
        bool start = false, commit = false;
        U mask = 0, overlay = 0;
        Request offer;
    };

    Attempt prepare(const Timing& t) {
        Attempt a;
        if (!monitor.halted && phase == Issue && !front.fifo.empty()) {
            job = execute(front.fifo.front(), x, machine, t);
            a.start = true;
        }
        if (!monitor.halted && phase == Retire)
            a.commit = !(job.store && stores.size() == 4) && !(job.fence && !stores.empty());

        // Older bytes are overwritten in FIFO order. While a read is in
        // flight the FIFO cannot change, so the same overlay stays live.
        bool load = (a.start && job.load) || phase == Memory;
        if (load) for (const auto& r : stores) if ((r.addr >> 2) == (job.addr >> 2)) {
            a.mask |= r.mask;
            a.overlay = merge(a.overlay, r.data, r.mask);
        }
        if (!waiting) {
            if (load && !held && a.mask != 15) a.offer = {job.addr, 15, 0, true, false};
            else if (!stores.empty()) a.offer = stores.front();
        }
        return a;
    }

    void advance(const Attempt& a, bool accepted, Response response,
                 U lane, U now, std::vector<Record>& records) {
        front.advance(a.start, a.commit, job);
        machine.advance(a.commit ? &job : nullptr);
        held = a.offer.write && !accepted;
        if (response) waiting = false;
        if (accepted) {
            if (a.offer.write) stores.pop_front();
            else waiting = true;
        }
        // A commit occupies the trace slot for the following clock.
        if (event) monitor.observe(*event, lane, now, records);
        event.reset();
        if (a.commit) {
            event = job;
            if (job.dest) x[job.dest] = job.value;
            if (job.store) stores.push_back({job.addr, job.be, job.wdata, true, true});
            phase = Issue;
        } else if (phase == Arithmetic) {
            if (!--job.extra) phase = Retire;
        } else if (phase == Memory || a.start) {
            if (!job.load) phase = job.extra ? Arithmetic : Retire;
            else if (a.mask == 15 || response) {
                job.value = job.extract(merge(response.value_or(0), a.overlay, a.mask));
                phase = Retire;
            } else phase = Memory;
        }
    }
};
}
