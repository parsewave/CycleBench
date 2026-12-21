#pragma once
#include "memory.h"

namespace vp {
struct Directory {
    // Subpriorities within the four classes. A patrol competes after
    // control traffic when urgent and below prefetch when opportunistic.
    enum Priority {
        Eviction,
        RecordChange,
        UrgentPatrol,
        StarvedUpgrade,
        NormalUpgrade,
        LocalOrPromoted,
        DemandMiss,
        Speculative,
        Ineligible
    };
    struct Entry {
        int op = 0, line = 0, src = 0, age = 0;
        Wide data = 0;
        bool ownership() const { return op == GetM || op == Upgrade; }
        int set() const { return line % 64; }
    };
    struct Client {
        bool valid = false;
        int addr = 0, lease = 0, broken = 0, credit = 0;
    };
    struct Way {
        bool valid = false, dirty = false, ref = false, exclusive = false;
        int tag = 0, sharers = 0, age = 0;
    };
    struct Transaction {
        bool valid = false, install = false, fetched = false, fetch = false;
        bool victim = false, reserved = false;
        int line = 0, old = 0, way = 0, src = 0, wb = 0, op = 0, probe = 0, answer = 0;
        int send = 0, owe = 0, mask = 0, delay = 0, age = 0;
        Wide data = 0;
        int index() const { return line % 64 * 4 + way; }
        int snoop() const { return victim ? old : line; }
    };
    struct Write {
        bool used = false, ready = false, sent = false, keep = false;
        int line = 0, src = 0;
        Wide data = 0;
    };
    struct Decision {
        bool hit = false, fail = false, control = false;
        int index = 0, tier = Ineligible, buffer = -1, racing = -1;
        std::array<bool, 4> pinned{};
    };
    int psel = timing::SelectAt, bip = 0;
    std::array<Way, 256> table{};
    std::array<Transaction, 4> slots{};
    std::array<Write, 4> buffer{};
    std::array<Client, 3> cores{};
    Queue<Entry, 8> q;
    bool drain = false, read = false, copy = false, owner = false, second = false, inflight = false;
    int period = 0, debt = 0, hold = 0, cursor = 0, scan = 0, read_slot = 0, copy_slot = 0, answer = 0;
    bool probe_valid = false, reply_valid = false, memory_valid = false;
    int probe_dst = 0, reply_dst = 0;
    Packet probe{}, reply{};
    MemoryRequest memory{};
    std::array<int, 3> injected{};
    bool alias(int addr) const {
        return std::any_of(buffer.begin(), buffer.end(),
                           [&](auto &w) { return w.used && w.line == addr; });
    }
    int address(int index) const { return table[index].tag * 64 + index / 4; }
    Decision classify(unsigned pos, int free_count, int writes, bool full, bool output_free) const;
    void issue(Directory &n, int m, int wb, Entry e, Decision d) const;
    static Packet pack(int op, int line, int origin, bool flag = false, Wide data = 0) {
        return {op, line, Fabric::Home, origin, flag, data};
    }
    bool clock(Fabric &net, MemoryLink &link, Ram<256> &l2, bool flush);
};
// Eligibility precedes ranking. A matching outstanding dirty victim
// accepts a racing PutM into its reservation, never into a new line.
inline Directory::Decision Directory::classify(unsigned pos, int free_count, int writes, bool full,
                                               bool output_free) const {
    const auto &e = q[pos];
    const auto &client = cores[e.src];
    for (unsigned k = 0; k < pos; k++)
        if (e.op != PutM && e.line == q[k].line && e.src == q[k].src) return {};
    for (int j = 0; j < 3; j++) {
        auto &peer = cores[j];
        if (e.ownership() && e.src != j && peer.valid && peer.addr == e.line && peer.lease) return {};
    }
    Decision d;
    for (auto &t : slots) {
        if (!t.valid) continue;
        if (t.line == e.line) return {};
        if (t.victim && t.old == e.line) {
            if (e.op != PutM) return {};
            if (t.reserved && (t.owe >> e.src & 1) && !buffer[t.wb].ready) d.racing = t.wb;
        }
        if (t.line % 64 == e.set()) d.pinned[t.way] = true;
    }
    for (int j = 0; j < 4; j++)
        if (buffer[j].ready && buffer[j].line == e.line) d.buffer = j;
    int start = e.set() * 4;
    d.index = start;
    int best = -1;
    for (int k = 0; k < 4; k++) {
        const auto &way = table[start + k];
        if (way.valid && address(start + k) == e.line) {
            d.hit = true;
            d.index = start + k;
            break;
        }
        int score = way.valid ? way.age : 4;
        if (!d.pinned[k] && score > best) {
            best = score;
            d.index = start + k;
        }
    }
    const auto &w = table[d.index];
    d.fail = e.op == Upgrade &&
             !(client.valid && client.addr == e.line && d.hit && (w.sharers >> e.src & 1));
    d.control = e.op == Mark || e.op == Commit || e.op == PutM || d.fail;
    if ((e.op == PutM || d.fail) && !output_free) return {};
    if (!d.control) {
        if (!free_count) return {};
        if (e.op == Prefetch && (free_count < timing::PrefetchFree || writes >= timing::DrainHi))
            return {};
        if (!d.hit) {
            if (best < 0) return {};
            if (w.valid && (w.dirty || w.exclusive) && (full || alias(address(d.index)))) return {};
        }
    }
    if (e.op == PutM)
        d.tier = Eviction;
    else if (e.op == Mark || e.op == Commit)
        d.tier = RecordChange;
    else if (e.op == Upgrade)
        d.tier = client.broken >= timing::StarveAt ? StarvedUpgrade : NormalUpgrade;
    else if (e.op == Prefetch)
        d.tier = Speculative;
    else if (d.hit || d.buffer >= 0 || e.age + client.credit >= timing::PromoteAt)
        d.tier = LocalOrPromoted;
    else
        d.tier = DemandMiss;
    return d;
}
// Pin at allocation. Choose insertion from the pre-grant selector, then
// account for the leader miss. A pending owner response can replace a
// synchronous victim read before it is sent to memory.
inline void Directory::issue(Directory &n, int m, int wb, Entry e, Decision d) const {
    auto &t = n.slots[m];
    auto &w = table[d.index];
    int origin = 1 << e.src, other = d.hit ? w.sharers & ~origin : 0;
    bool from_buffer = !d.hit && d.buffer >= 0;
    t.valid = true;
    t.line = e.line;
    t.way = d.index % 4;
    t.src = e.src;
    t.op = e.op;
    t.old = address(d.index);
    t.victim = !d.hit && w.valid;
    t.install = !d.hit;
    t.reserved = t.victim && w.exclusive;
    t.wb = wb;
    t.mask = origin | (e.ownership() ? 0 : other);
    t.answer = e.op == Upgrade             ? ScAck
               : e.op == GetM              ? DataM
               : e.op == Prefetch || other ? DataS
                                           : DataE;
    t.probe = !d.hit ? BackInv : !w.exclusive ? Inv : e.ownership() ? FwdM : FwdS;
    t.send = t.owe = t.victim ? w.sharers : d.hit && (e.ownership() || w.exclusive) ? other : 0;
    t.fetch = !d.hit && !from_buffer;
    t.fetched = !t.fetch;
    if (from_buffer) t.data = buffer[d.buffer].data;
    t.delay = d.hit ? timing::HitCycles - 2 : from_buffer ? timing::BufferCycles - 2 : 0;
    bool simple = e.set() / timing::LeaderStride < 4 && e.set() % timing::LeaderStride == 0;
    bool rare =
        e.set() / timing::LeaderStride < 4 && e.set() % timing::LeaderStride == timing::RareOffset;
    bool bimodal = rare || (!simple && psel < timing::SelectAt);
    t.age = bimodal && bip ? timing::RareAge : timing::StaticAge;
    n.read_slot = m;
    n.read = d.hit;
    auto &chosen = n.table[d.index];
    if (d.hit) {
        chosen.age = timing::ReuseAge;
        chosen.ref = true;
        n.hold = timing::HitCycles - 2;
    } else {
        chosen.valid = false;
        n.psel = std::clamp(psel + rare - simple, 0, 1023);
        if (bimodal) n.bip = (bip + 1) % timing::BipPeriod;
        if (w.valid) {
            for (int k = 0; k < 4; k++)
                if (!d.pinned[k]) n.table[e.set() * 4 + k].age += 3 - w.age;
            if (w.dirty || w.exclusive) {
                n.copy = true;
                n.copy_slot = wb;
                n.owner = w.exclusive;
                n.buffer[wb] = {true, false, false, w.dirty, t.old, e.src, buffer[wb].data};
            }
        }
    }
}

inline bool Directory::clock(Fabric &net, MemoryLink &link, Ram<256> &l2, bool flush) {
    auto n = *this;
    constexpr int home = Fabric::Home;
    auto &requests = net.rx[home][Fabric::Request];
    auto &acks = net.rx[home][Fabric::Response];
    auto incoming = requests.front(), fromPeer = acks.front();
    auto returned = link.incoming.front();
    bool probeReady = net.ready(home, Fabric::Probe, probe_dst);
    bool replyReady = net.ready(home, Fabric::Response, reply_dst);
    net.send(home, Fabric::Probe, probe_dst, probe_valid, probe);
    net.send(home, Fabric::Response, reply_dst, reply_valid, reply);
    net.take[home][Fabric::Request] = q.room();
    link.offer = memory_valid;
    link.request = memory;
    int i = returned.id;
    link.takeReturn =
        returned.write ? buffer[i].used && buffer[i].sent : slots[i].valid && !slots[i].fetched;
    Wide previous = l2.output;
    auto ram = [&](int j, bool write = false, Wide data = 0) { l2.access(j, write, AllBytes, data); };

    // Each pump picks the lowest eligible record, independently of
    // directory dispatch. Reserved WBB entries consume space immediately.
    int free_m = 0, free_w = 0, free_count = 0, occupancy = 0, wb = -1, rd = -1, send = -1, ack = -1,
        complete = -1;
    bool full = true, pinned = false, output_free = !reply_valid || replyReady;
    int visit = flush ? scan % 256 : cursor;
    for (int j = 3; j >= 0; --j) {
        auto &w = buffer[j];
        if (!w.used) {
            free_w = j;
            full = false;
        }
        if (w.ready) {
            occupancy++;
            if (!w.sent) wb = j;
        }
        auto &t = slots[j];
        if (!t.valid) {
            free_m = j;
            free_count++;
            continue;
        }
        pinned |= t.index() == visit;
        if (t.fetch) rd = j;
        if (t.send) send = j;
        if ((t.owe >> fromPeer.src & 1) && t.snoop() == int(fromPeer.line)) ack = j;
        if (!t.delay && t.fetched && !t.owe && (!inflight || j != answer)) complete = j;
    }
    n.drain = occupancy >= timing::DrainHi || (drain && occupancy > timing::DrainLo);
    link.drainWrites = n.drain;
    bool drained = scan == 256 && q.empty() && free_count == 4 && !reply_valid && !memory_valid &&
                   std::none_of(buffer.begin(), buffer.end(), [](auto w) { return w.used; });
    bool acceptAck = net.take[home][Fabric::Response] =
        ack >= 0 && (!fromPeer.flag || second) && (!hold || second);
    n.second = ack >= 0 && !acks.empty() && fromPeer.flag && !hold && !second;
    bool bypass =
        n.second && !slots[ack].victim && output_free && slots[ack].owe == (1 << fromPeer.src);
    if (bypass) complete = ack;
    bool finishing = bypass || (complete >= 0 && output_free && !n.second && !hold);
    bool schedule = !hold && !n.second && !finishing && !second;
    bool dirty = table[visit].valid && table[visit].dirty && (flush || !table[visit].sharers);
    bool space = !full && !alias(address(visit));
    // Tie order is class, greatest deficit, oldest age, lowest core,
    // then position in the compact queue.
    std::array<bool, 3> eligible{};
    Decision d;
    int selected = -1;
    auto key = [&](int j, Decision a) {
        auto &e = q[j];
        return std::make_tuple(a.tier, -cores[e.src].credit, -e.age, e.src, j);
    };
    for (unsigned j = 0; j < q.size(); j++) {
        auto a = classify(j, free_count, occupancy, full, output_free);
        if (a.tier == Ineligible) continue;
        eligible[q[j].src] = true;
        if (selected < 0 || key(j, a) < key(selected, d)) {
            selected = j;
            d = a;
        }
    }
    bool patrol = schedule && !pinned &&
                  (flush ? (scan < 256 && q.empty() && free_count == 4 && (!dirty || space))
                         : debt && ((debt >= timing::ScrubUrgent && d.tier > UrgentPatrol) ||
                                    (free_count == 4 && selected < 0)));
    bool grant = schedule && !patrol && selected >= 0;
    auto e = grant ? q[selected] : Entry{};
    bool instant = grant && (e.op == PutM || d.fail);

    // Independent output pumps see only previously allocated work.
    if (!memory_valid || link.outgoing.room()) {
        n.memory_valid = wb >= 0 || rd >= 0;
        if (wb >= 0 && (rd < 0 || n.drain)) {
            auto &b = buffer[wb];
            n.buffer[wb].sent = true;
            n.memory = {true, b.line, b.src, wb, b.data};
        } else if (rd >= 0) {
            auto &t = slots[rd];
            n.memory = {false, t.line, t.src, rd, 0};
            n.slots[rd].fetch = false;
        }
    }
    if (!probe_valid || probeReady) {
        n.probe_valid = send >= 0;
        if (send >= 0) {
            auto &t = slots[send];
            n.probe_dst = __builtin_ctz(unsigned(t.send));
            n.probe = pack(t.probe, t.snoop(), t.src, 0, injected[n.probe_dst]);
            n.slots[send].send ^= 1 << n.probe_dst;
        }
    }
    if (reply_valid && replyReady) n.injected[reply_dst] = (injected[reply_dst] + 1) % 16;
    if (reply_valid && replyReady && inflight) n.slots[answer].valid = false;
    if (output_free) {
        n.reply_valid = instant || finishing;
        n.inflight = finishing;
        if (instant) {
            n.answer = 0;
            n.reply_dst = e.src;
            n.reply = pack(e.op == PutM ? PutAck : ScAck, e.line, e.src);
        }
        if (finishing) {
            auto &t = slots[complete];
            int j = t.index();
            n.answer = complete;
            n.reply_dst = t.src;
            Wide word = bypass ? fromPeer.data : read && read_slot == complete ? previous : t.data;
            bool flags = t.op == Upgrade || t.op == Prefetch;
            n.reply = pack(t.answer, t.line, t.src, flags, word);
            auto &w = n.table[j];
            w.valid = true;
            w.sharers = t.mask;
            w.tag = t.line / 64;
            w.exclusive = t.answer != DataS;
            if (t.install) {
                w.ref = true;
                w.dirty = false;
                w.age = t.age;
                ram(j, true, t.data);
            }
        }
    }
    for (auto &t : n.slots)
        if (t.delay) t.delay--;
    for (auto &u : n.cores)
        if (u.lease) u.lease--;
    if (read) n.slots[read_slot].data = previous;
    if (copy) {
        n.buffer[copy_slot].data = previous;
        if (!owner) n.buffer[copy_slot].ready = true;
    }
    n.read = n.copy = n.owner = false;
    if (!link.incoming.empty() && link.takeReturn) {
        if (returned.write) {
            auto &b = n.buffer[i];
            b.sent = b.used = b.ready = false;
        } else {
            n.slots[i].data = returned.data;
            n.slots[i].fetched = true;
        }
    }
    // Dirty data is captured on the first beat and its ACK is consumed
    // on the next. The final owner can bypass directly into a reply.
    if (n.second) {
        auto &t = slots[ack];
        if (t.reserved) {
            auto &b = n.buffer[t.wb];
            b.data = fromPeer.data;
            b.keep = true;
        }
        if (!t.victim) {
            ram(t.index(), true, fromPeer.data);
            n.table[t.index()].dirty = true;
            n.slots[ack].data = fromPeer.data;
        }
    }
    if (!acks.empty() && acceptAck) {
        auto &t = n.slots[ack];
        t.owe &= ~(1 << fromPeer.src);
        if (t.reserved) {
            auto &b = n.buffer[t.wb];
            if (b.keep || (grant && d.racing == t.wb))
                b.ready = true;
            else
                b.used = false;
        }
    }

    // Patrol only visits an unpinned way. The final ungraded scan
    // also waits for an empty request queue and all transactions to retire.
    if (n.hold) --n.hold;
    if (!flush) {
        n.scan = 0;
        if (patrol) {
            n.cursor = (cursor + 1) % 256;
            --n.debt;
            n.hold = timing::ScrubCost - 1;
        }
        if (++n.period == timing::ScrubPeriod) {
            n.period = 0;
            n.debt = std::min(n.debt + 1, 4);
        }
    } else if (patrol)
        ++n.scan;
    if (patrol) {
        auto &w = n.table[visit];
        if (dirty && space) {
            n.copy = true;
            n.copy_slot = free_w;
            n.buffer[free_w] = {true, false, false, true, address(visit), 3, buffer[free_w].data};
            w.dirty = false;
            ram(visit);
        } else if (w.valid && !w.ref && w.age < 3)
            ++w.age;
        else
            w.ref = false;
    }
    // Leases are attached only to acknowledged registrations. A broken
    // reservation and a bypass can contribute credit on the same grant.
    auto reserve = [&](int j, int line) {
        auto &u = n.cores[j];
        u.valid = true;
        u.addr = line;
        u.lease = cores[j].broken >= timing::StarveAt ? timing::LeaseCycles : 0;
    };
    if (grant) {
        auto &w = table[d.index];

        if (!d.control) {
            issue(n, free_m, free_w, e, d);
            if (d.hit || n.copy) ram(d.index);
        }
        if (e.op == PutM && d.hit && w.exclusive && (w.sharers >> e.src & 1)) {
            auto &u = n.table[d.index];
            u.exclusive = false;
            u.sharers = 0;
            u.dirty = true;
            ram(d.index, true, e.data);
        }
        if (d.racing >= 0) {
            n.buffer[d.racing].data = e.data;
            n.buffer[d.racing].keep = true;
        }
        int cost = d.control || (!d.hit && d.buffer >= 0) ? timing::SmallCost
                   : d.hit                                ? timing::ReadCost
                                                          : timing::MissCost;
        for (int k = 0; k < 3; k++) {
            auto &u = n.cores[k];
            int gain = k == e.src ? -cost : eligible[k] ? timing::BypassGain : 0;
            if (!d.control && u.valid) {
                bool broken = e.ownership() && e.src != k && u.addr == e.line;
                if (broken) {
                    gain += timing::BreakGain;
                    u.broken = std::min(15, u.broken + 1);
                }
                if (broken || (!d.hit && w.valid && u.addr == address(d.index))) {
                    u.valid = false;
                    u.lease = 0;
                }
            }
            u.credit = std::clamp(u.credit + gain, 0, 63);
        }
        if (e.op == Commit || e.op == Upgrade) {
            auto &u = n.cores[e.src];
            u.valid = false;
            u.lease = 0;
            if (!d.fail) u.broken = 0;
        }
        if (e.op == Mark && d.hit && (w.sharers >> e.src & 1)) reserve(e.src, e.line);
        n.q.erase(selected);
    }
    if (reply_valid && replyReady && inflight && slots[answer].op == ReserveRead)
        reserve(slots[answer].src, slots[answer].line);
    for (auto &entry : n.q)
        entry.age = std::min(31, entry.age + 1);
    if (q.room() && !requests.empty())
        n.q.push_back({int(incoming.op), int(incoming.line), int(incoming.src), 0, incoming.data});
    *this = std::move(n);
    return drained;
}
} // namespace vp
