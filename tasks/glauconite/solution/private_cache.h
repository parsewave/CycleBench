#pragma once
#include "types.h"

namespace vp {
struct PrivateCache {
    enum State { Invalid, Shared, Exclusive, Modified };
    struct Way {
        int state = Invalid, tag = 0, age = 0;
        bool unseen = false;
    };
    struct Stream {
        int last = 0, step = 0, conf = 0, age = 0;
        bool valid = false;
    };
    static constexpr int AccuracyWindow = 16;
    std::array<Way, 64> ways{};
    Queue<Access, 6> posts;
    std::array<Stream, 4> streams{};
    Access miss;
    bool urgent = false, busy = false, shared = false, evict = false, saving = false, put = false,
         stale = false;
    bool readback = false, reserved = false, pf = false, sent = false, merged = false, second = false,
         high = false;
    bool half = false, read = false, reply = false, bad = false, tx = false;
    Wide copy = 0;
    Packet request;
    uint32_t result = 0;
    int popped = 0, scan = 0, pin = 0, old = 0, monitor = 0, retry = 0, backoff = 0, future = 0,
        next = 0;
    int issued = 0, useful = 0, cool = 0, offset = 0;
    int find(int line) const {
        for (int w = 0; w < 4; ++w) {
            int j = line % 16 * 4 + w;
            if (ways[j].state && ways[j].tag == line / 16) return j;
        }
        return -1;
    }
    int victim(int line, bool speculative) const {
        int idx = -1;
        for (int w = 0; w < 4; w++) {
            int j = line % 16 * 4 + w;
            if ((busy && j == pin) || (speculative && ways[j].state == Modified)) continue;
            if (!ways[j].state) return j;
            if (idx < 0 || ways[j].age > ways[idx].age) idx = j;
        }
        return idx;
    }
    void age(int j, bool speculative) {
        if (!ways[j].state) return;
        if (monitor == ways[j].tag * 16 + j / 4) reserved = false;
        int amount = 3 - ways[j].age;
        for (int k = j / 4 * 4; k < j / 4 * 4 + 4; k++)
            if (!(speculative && busy && k == pin) && !(speculative && ways[k].state == Modified))
                ways[k].age += amount;
    }
    Stream train(int line);
    CacheReply clock(int core, const Queue<Access, 2> &lsuQueue, Fabric &net, Ram<64> &ram, bool flush);
};
inline PrivateCache::Stream PrivateCache::train(int line) {
    auto it = std::find_if(streams.begin(), streams.end(),
                           [&](auto s) { return s.valid && s.conf > 0 && line == s.last + s.step; });
    if (it == streams.end())
        it = std::find_if(streams.begin(), streams.end(), [&](auto s) {
            return s.valid && !s.conf && line != s.last && std::abs(line - s.last) <= timing::MaxStride;
        });
    if (it == streams.end()) {
        it = std::find_if(streams.begin(), streams.end(), [](auto s) { return !s.valid; });
        if (it == streams.end()) {
            it = std::max_element(streams.begin(), streams.end(),
                                  [](auto a, auto b) { return a.age < b.age; });
            int bump = 3 - it->age;
            for (auto &s : streams)
                s.age += bump;
        }
        *it = {line, 0, 0, timing::StreamAge, true};
    } else
        *it = {line, line - it->last, std::min(it->conf + 1, 3), 0, true};
    return *it;
}
inline CacheReply PrivateCache::clock(int core, const Queue<Access, 2> &lsuQueue, Fabric &net,
                                      Ram<64> &ram, bool flush) {
    // Sample the previous edge before granting the single cache port.
    auto n = *this;
    const auto &probes = net.rx[core][Fabric::Probe];
    const auto &replies = net.rx[core][Fabric::Response];
    auto snoopMsg = probes.front(), fill = replies.front();
    auto lsu = lsuQueue.front();
    bool valid = !lsuQueue.empty();
    bool requestSpace = net.ready(core, Fabric::Request, Fabric::Home);
    bool ackSpace = net.ready(core, Fabric::Response, Fabric::Home);
    auto packet = [&](int code, int line, int origin, bool dirty, Wide data) {
        return Packet{code, line, core, origin, dirty, data};
    };
    auto load = [](Wide data, int off, bool half) {
        return Word(data >> (8 * off)) & (half ? 65535u : ~0u);
    };
    net.send(core, Fabric::Request, Fabric::Home, tx, request);
    Wide previous = ram.output;
    CacheReply y;
    y.drained = scan == 64 && !evict && !tx;
    y.valid = reply;
    y.failed = bad;
    y.data = read ? load(previous, offset, half) : result;
    auto port = [&](int j, bool write, unsigned mask = AllBytes, Wide data = 0) {
        ram.access(j, write, mask, data);
    };
    // The pending request can be replaced only on acceptance. A dirty
    // eviction uses the next vacancy before a new demand or prefetch.
    bool room = !tx || requestSpace;
    n.tx = !room;
    n.bad = n.reply = n.read = n.readback = n.saving = false;
    n.result = 0;
    n.backoff = std::max(0, backoff - 1);
    n.cool = std::max(0, cool - 1);
    n.urgent = int(posts.size()) >= timing::StoreHi || (urgent && int(posts.size()) > timing::StoreLo);
    if (!flush) n.scan = 0;
    if (saving) n.copy = previous;
    bool send_put = room && evict && !put;
    if (send_put) {
        n.request = packet(PutM, old, core, false, n.copy);
        n.tx = n.put = true;
    }
    int probe = snoopMsg.line, site = find(probe);
    bool from_copy = evict && !stale && old == probe;
    bool dirty = from_copy || (site >= 0 && ways[site].state == Modified);
    // VC1 may overtake an earlier reply. The tag is the producer
    // cursor modulo 16. Two transmit and two receive slots can be ahead.
    unsigned distance = (unsigned(snoopMsg.data) - popped) & 15;
    bool blocked = distance >= 1 && distance <= 4 &&
                   ((busy && miss.line() == probe) || (pf && sent && future == probe));
    bool snoop = !probes.empty() && !blocked;
    bool ackValid = snoop && (!dirty || from_copy || readback);
    auto ack = packet(dirty ? FwdData : InvAck, probe, snoopMsg.origin, dirty,
                      !dirty      ? 0
                      : from_copy ? n.copy
                                  : previous);
    net.send(core, Fabric::Response, Fabric::Home, ackValid, ack);
    bool ackSent = net.take[core][Fabric::Probe] = ackValid && ackSpace;
    int answer = fill.op, addr = fill.line;
    bool pre = answer != ScAck && answer != PutAck && fill.flag && pf && future == addr;
    bool acceptReply = net.take[core][Fabric::Response] =
        !snoop && (pre || (answer == PutAck && evict && old == addr) || (busy && addr == miss.line()));
    bool arrive = acceptReply && !replies.empty();
    if (arrive) n.popped = (popped + 1) % 16;
    bool held = (busy && !miss.post()) || merged;

    bool post = lsu.post(), demand = valid && !flush && !held && !post;
    bool push = post && !held && !flush && posts.room();
    bool direct = false, overlap = false;
    uint32_t bypass = 0;
    // Youngest overlapping post wins. An uncovered part of a word
    // forces drain, but a disjoint halfword does not disqualify an older post.
    if (demand && lsu.load()) {
        for (auto it = posts.end(); it != posts.begin();) {
            --it;
            if (it->addr / 4 != lsu.addr / 4) continue;
            if (it->op == STH && lsu.op == LDH && (it->addr ^ lsu.addr) & 2) continue;
            overlap = it->op == STH && lsu.op == LDW;
            direct = !overlap;
            bypass = it->data;
            if (lsu.op == LDH)
                bypass = (bypass >> ((it->op == STW && (lsu.addr & 2)) ? 16 : 0)) & 65535;
            break;
        }
    }
    bool drain = !posts.empty() && (!demand || n.urgent || !lsu.load() || overlap);
    Access a = drain ? posts.front() : lsu;
    int line = a.line(), h = find(line);
    bool ready = false, pop = false, launch = false, success = false, fail = false, used = false;
    auto displace = [&](int j) {
        n.old = ways[j].tag * 16 + j / 4;
        n.saving = n.evict = true;
        n.put = n.stale = false;
        n.ways[j].state = Invalid;
        if (n.old == monitor) n.reserved = false;
        port(j, false);
    };
    // Port priorities. Dirty snoops require a read edge before the ACK.
    if (snoop) {
        if (dirty && !from_copy && !readback) port(site, false);
        n.readback = dirty && !from_copy && !ackSent;
        if (ackSent) {
            if (from_copy) n.stale = true;
            bool downgrade = snoopMsg.op == FwdS;
            if (site >= 0) {
                n.ways[site].state = downgrade ? Shared : Invalid;
                if (!downgrade) n.ways[site].unseen = false;
            }
            if (probe == monitor && !downgrade) n.reserved = false;
        }
    } else if (arrive) {
        if (answer == PutAck)
            n.evict = false;
        else if (pre) {
            int j = victim(addr, true);
            if (j >= 0) {
                n.age(j, true);
                n.ways[j] = {answer == DataE ? Exclusive : Shared, addr / 16, timing::PrefetchAge,
                             !merged};
                port(j, true, 65535, fill.data);
            }
            n.pf = n.sent = n.merged = false;
            if (merged) {
                used = n.reply = true;
                n.result = load(fill.data, offset, half);
            }
        } else {
            n.busy = false;
            fail = answer == ScAck && !fill.flag;
            success = !fail && miss.op == SCW;
            pop = miss.post();
            n.reply = !pop;
            if (!fail) {
                n.ways[pin] = {miss.write()      ? Modified
                               : answer == DataE ? Exclusive
                                                 : Shared,
                               addr / 16, shared ? timing::HitAge : timing::DemandAge, false};
                Wide data = fill.data;
                if (miss.write())
                    data = merge(data, miss.lanes(), miss.bus());
                else
                    n.result = load(data, miss.addr % 16, miss.op == LDH);
                port(pin, true, answer == ScAck ? miss.lanes() : 65535, data);
            }
            if (miss.op == LRW) {
                n.reserved = true;
                n.monitor = addr;
            }
        }
    } else if (direct && !drain) {
        ready = true;
        n.result = bypass;
    } else if (flush && !busy && posts.empty() && !pf && !second && !evict && scan < 64) {
        if (ways[scan].state == Modified) displace(scan);
        ++n.scan;
    } else if (!busy && !merged) {
        if (demand && !drain && a.op == FENCE) ready = !evict && !pf && !second;
        if (drain || (demand && a.op != FENCE && (a.op != LRW || !backoff))) {
            bool candidate = h >= 0;
            bool can_send = room && !send_put;
            bool atomic = a.op == LRW || a.op == SCW;
            if (a.op == SCW && !(reserved && monitor == line && candidate))
                ready = fail = true;
            else if (candidate && (!a.write() || ways[h].state != Shared)) {
                if (!atomic || can_send) {
                    used = ways[h].unseen;
                    n.ways[h].age = timing::HitAge;
                    n.ways[h].unseen = false;
                    ready = !drain;
                    if (a.write()) {
                        n.ways[h].state = Modified;
                        pop = drain;
                        success = !drain;
                        port(h, true, a.lanes(), a.bus());
                    } else {
                        n.read = true;
                        n.offset = a.addr % 16;
                        n.half = a.op == LDH;
                        port(h, false);
                    }
                    if (atomic) {
                        n.tx = true;
                        n.request = packet(success ? Commit : Mark, line, core, false, 0);
                        if (a.op == LRW) {
                            n.reserved = true;
                            n.monitor = line;
                        }
                    }
                }
            } else if (pf && future == line) {
                if (a.load() && !candidate) {
                    ready = n.merged = true;
                    n.offset = a.addr % 16;
                    n.half = a.op == LDH;
                }
            } else if (!evict && room) {
                launch = true;
                n.busy = true;
                n.shared = candidate;
                n.miss = a;
                n.pin = candidate ? h : victim(line, false);
                ready = !drain;
                if (candidate) {
                    n.ways[h].age = timing::HitAge;
                    n.ways[h].unseen = false;
                } else {
                    n.age(n.pin, false);
                    if (ways[n.pin].state == Modified) displace(n.pin);
                    n.ways[n.pin].state = Invalid;
                }
                n.tx = true;
                n.request = packet(a.op == SCW   ? Upgrade
                                   : a.op == LRW ? ReserveRead
                                   : drain       ? GetM
                                                 : GetS,
                                   line, core, false, 0);
                if (a.op == SCW) n.reserved = false;
                if (!atomic && !candidate) {
                    auto stream = n.train(line);
                    int look = line + stream.step;
                    if (!pf && !second && !cool && stream.conf >= timing::Confidence && look >= 0 &&
                        look < 4096 && find(look) < 0) {
                        n.pf = true;
                        n.future = look;
                        int extra = look + stream.step;
                        n.second = high && extra >= 0 && extra < 4096;
                        n.next = extra & 4095;
                    }
                }
            }
        }
    }
    // The second prediction is checked again after the first returns.
    if (!pf && second && !cool) {
        n.second = false;
        if (find(next) < 0 && !(busy && miss.line() == next) && !(launch && line == next)) {
            n.pf = true;
            n.future = next;
        }
    }
    if (used) n.useful = std::min(useful + 1, 31);
    if (pf && !sent && !n.tx && !cool) {
        n.tx = n.sent = true;
        n.request = packet(Prefetch, future, core, false, 0);
        if (++n.issued == AccuracyWindow) {
            n.high = useful + used >= timing::UsefulHi;
            if (useful + used < timing::UsefulLo) n.cool = timing::Cooldown;
            n.useful = n.issued = 0;
        }
    }
    // Only a new LR observes backoff. Unrelated work runs the timer down.
    if (fail || success) {
        n.reserved = false;
        n.retry = fail ? std::min(15, retry + 1) : 0;
        if (fail) {
            n.bad = true;
            n.result = 1;
            n.backoff =
                n.retry < timing::RetryAt
                    ? 0
                    : std::min(timing::MaxWait, timing::BaseWait << (n.retry - timing::RetryAt));
        }
    }
    y.accepted = !flush && !held &&
                 (post ? push
                       : ready || (lsu.op == FENCE && posts.empty() && !busy && !pf && !second &&
                                   !evict && !snoop && !arrive));
    if (pop) n.posts.erase(0);
    if (y.accepted && valid) {
        if (post) n.posts.push_back(lsu);
        if (post || (!launch && !n.merged)) n.reply = true;
    }
    *this = std::move(n);
    return y;
}
} // namespace vp
