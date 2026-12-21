#include "timing.h"

namespace tex {
namespace {
int setIndex(int a) {
    return (((a >> 3) & 32) | ((a << 1) & 24) | ((a >> 2) & 4) | (a & 3)) ^
        (((a >> 9) & 56) | ((a >> 14) & 6) | ((a >> 9) & 1));
}
int bankIndex(int a) { return (a ^ (a >> 4)) & 3; }
}

void Sampler::issue(int d, const Sample& s) {
    int id = s.stream * 6 + s.tag;
    Entry& e = table[id];
    e = {};
    e.sample = s;
    e.ready = d + 2;
    input[s.stream].push_back(id);
}

void Sampler::expand(int d) {
    // The expander can hold a following pass on the clock after
    // handoff. If that cycle is empty, the splitter must finish before
    // the next arbitration, including any requests that arrive meanwhile.
    if (d < nextGrant || d <= splitStart || (d > splitStart + 1 && d <= splitEnd)) return;
    auto can = [&](int i) {
        if (input[i].empty()) return false;
        const auto& head = table[input[i].front()];
        return head.ready <= d && (credits < 6 || head.sample.n == 1);
    };
    int id;
    bool again = !recirc.empty() && recirc.front().first <= d;
    if (again && (burst < 3 || (!can(0) && !can(1)))) {
        id = recirc.front().second;
        recirc.pop_front();
        ++burst;
    } else {
        int sid = can(ingress) ? ingress : 1 - ingress;
        if (!can(sid)) return;
        auto rank = [&](int i) {
            return 2 * pressure[i] + (table[input[i].front()].sample.pass[0].mip >= 2);
        };
        if (can(1 - sid) && rank(1 - sid) > rank(sid)) sid = 1 - sid;
        if (can(1 - sid) && rank(0) == rank(1)) ingress = 1 - sid;
        id = input[sid].front();
        input[sid].pop_front();
        burst = 0;
        if (table[id].sample.n > 1) ++credits;
    }
    auto& e = table[id];
    auto& p = e.sample.pass[e.pass];
    e.active = true;
    e.left = p.count;
    e.lane = 0;
    e.ready = d;
    splitStart = std::max(d, splitEnd);
    // When a grant must wait in the expander, allow two clocks for
    // backpressure to clear before granting another pass.
    nextGrant = d + (splitStart > d ? 3 : 1);
    splitEnd = splitStart + p.lead + 1;
    // Account for the expander and the registered path to translation.
    int t = std::max(splitEnd + 5, drain);
    for (int k = 0; k < p.count; ++k) {
        blocks.push_back({t, id, p.block[k], k});
        e.times[k] = limit + 1;
        ++t;
    }
    drain = t;
}

void Sampler::finish(int key, int t) {
    auto& e = table[key / 4];
    e.times[key % 4] = t;
    --e.left;
    e.ready = std::max(e.ready, t);
}

void Sampler::translate(int d) {
    if (blocks.empty() || blocks.front().time > d) return;
    // When the translation input holds a stalled walk, a masked
    // block can still leave the splitter on the zero-data path.
    if (blocks.front().time < d && blocks.size() > 1 && blocks[1].time <= d &&
       !cfg.zero(blocks.front().block.tile) && cfg.zero(blocks[1].block.tile)) {
        finish(blocks[1].key(), d);
        blocks.erase(blocks.begin() + 1);
    }
    auto req = blocks.front();
    int tile = req.block.tile;
    req.time = d;
    if (!cfg.zero(tile) && demand[req.stream()].size() >= demandCapacity) return;
    if (cfg.zero(tile)) {
        finish(req.key(), d);
    } else if (cfg.surf[tile >> 11] & 1) {
        translateFree = d + 2;
        int hit = tlb.find(tile);
        if (hit >= 0) {
            if (released >= 0) return;
            tlb.touch(hit);
            req.time = d + 1;
            enqueue(req);
        } else {
            int id = 0;
            while (id < 4 && (walking[id] || id == released)) ++id;
            if (id >= 4) return;
            walking[id] = true;
            walk[id] = req;
            int k = tile >> 6;
            int dir = directory.find(k);
            if (dir < 0) schedule(d + 3, 0x18000 | k, DirectoryRead, id);
            else {
                directory.touch(dir);
                schedule(d + 1, 0x10000 | tile, Page, id);
            }
        }
    } else {
        if (d < translateFree) return;
        enqueue(req);
    }
    blocks.pop_front();
}

void Sampler::enqueue(Request req) {
    demand[req.stream()].push_back(req);
    observe(req);
}

void Sampler::observe(Request r) {
    int tile = r.block.tile;
    auto& h = history[8 * r.stream() + 2 * (tile >> 11) + ((tile >> 8) & 1)];
    int x = (tile & 15) * 4 + (r.block.sub & 3);
    int y = ((tile >> 4) & 15) * 4 + (r.block.sub >> 2);
    int dx = x - h.x, dy = y - h.y;
    if (h.valid && (dx || dy)) {
        bool match = h.dx == dx && h.dy == dy;
        if (match) h.confidence = std::min(3, h.confidence + 1);
        else if (h.confidence > 0) --h.confidence;
        else { h.dx = dx; h.dy = dy; h.confidence = 1; }
        if (match && h.confidence >= 2 && parentProbe != r.time) {
            auto predict = [&](int bx, int by, int m, int delay) {
                int dim = std::max(1, 64 >> m);
                if (bx < 0 || by < 0 || bx >= dim || by >= dim || prefetch.size() >= 4) return;
                int v = (tile & 0x1800) | (m << 8) | ((by >> 2) << 4) | (bx >> 2);
                if (cfg.zero(v) || ((cfg.surf[v >> 11] & 1) && tlb.find(v) < 0)) return;
                // The staged parent owns the next prefetch port cycle.
                if (m != r.mip()) parentProbe = r.time + 1;
                prefetch.push_back({r.time + delay, -1, {v, ((by & 3) << 2) | (bx & 3)}});
            };
            predict(x + dx, y + dy, r.mip(), 2);
            if (r.mip() < 7) predict((x + dx) >> 1, (y + dy) >> 1, r.mip() + 1, 3);
        }
    }
    h.valid = true;
    h.x = x;
    h.y = y;
}

void Sampler::cache(int d) {
    if (cacheFree > d) return;
    if (!fills.empty()) {
        auto& m = miss[fills.front()];
        auto& set = sets[setIndex(m.addr)];
        int way = -1;
        for (int i = 0; i < 4; ++i) if (set[i].addr < 0) { way = i; break; }
        if (way < 0) {
            int oldest = 0;
            for (auto& line : set) oldest = std::max(oldest, line.age);
            int candidate[4], count = 0;
            for (int i = 0; i < 4; ++i) {
                set[i].age += 3 - oldest;
                if (set[i].age == 3) candidate[count++] = i;
            }
            way = candidate[0];
            // For a two-way tie, prefer to keep the row with a block
            // outstanding. A macro-tile row contains four adjacent blocks.
            if (count == 2) {
                auto pending = [&](int i) {
                    for (auto& other : miss) {
                        if (&other != &m && other.addr >= 0 &&
                            (other.addr >> 2) == (set[i].addr >> 2)) return true;
                    }
                    return false;
                };
                if (pending(way) && !pending(candidate[1])) way = candidate[1];
            }
        }
        // Re-reference prediction. Coarse blocks start one step closer
        // to reuse, prefetches one step closer to eviction.
        set[way] = {m.addr, 2 + int(m.prefetch) - int(m.mip >= 2)};
        for (int i : m.waiting) {
            fanout = std::max(fanout, d + 2);
            finish(i, fanout++);
        }
        m = {};
        fills.pop_front();
        cacheFree = std::max(d + 2, fanout - 1);
        return;
    }
    auto ready = [&](int s) { return !demand[s].empty() && demand[s].front().time <= d; };
    int s = ready(cacheTurn) ? cacheTurn : 1 - cacheTurn;
    auto rank = [&](int i) {
        return 2 * pressure[i] + (demand[i].front().mip() >= 2);
    };
    bool competing = ready(0) && ready(1);
    if (competing && rank(1 - s) > rank(s)) s = 1 - s;
    bool speculative = !ready(s);
    if (speculative && (prefetch.empty() || prefetch.front().time > d || probe > d)) return;
    auto& q = speculative ? prefetch : demand[s];
    auto req = q.front();
    int addr = req.block.address(cfg);
    auto& set = sets[setIndex(addr)];
    int way = -1, hit = -1, free = -1;
    for (int i = 0; i < 4; ++i) if (set[i].addr == addr) way = i;
    for (int i = 7; i >= 0; --i) {
        if (miss[i].addr == addr) hit = i;
        if (miss[i].addr < 0) free = i;
    }
    if (!speculative && way < 0 && (hit >= 0 ? miss[hit].waiting.size() >= 4 : free < 0)) return;
    if (competing && rank(0) == rank(1)) cacheTurn = 1 - s;
    q.pop_front();
    if (speculative) probe = d + 3;

    cacheFree = d + 2;
    if (way >= 0) {
        if (speculative) cacheFree = d + 1;
        if (!speculative) {
            set[way].age = std::max(0, set[way].age - 1);
            fanout = std::max(fanout, d + 2);
            finish(req.key(), fanout++);
        }
    } else if (hit >= 0) {
        auto& m = miss[hit];
        if (!speculative) {
            m.waiting.push_back(req.key());
            m.prefetch = false;
        }
        cacheFree = d + 1;
    } else if (free >= 0) {
        auto& m = miss[free];
        m.addr = addr;
        m.mip = req.mip();
        m.prefetch = speculative;
        if (!speculative) m.waiting.push_back(req.key());
        schedule(d, addr, Texture, free);
    }
}

void Sampler::memory(int d) {
    // The walk and texture request links can transfer together when
    // they target different banks. Each bank has one enqueue port.
    auto walkReq = requests.end(), textureReq = requests.end();
    for (auto it = requests.begin(); it != requests.end() && it->first <= d; ++it) {
        auto& next = it->second.type ? walkReq : textureReq;
        // Outstanding walkers drive a low-slot-first selector. A
        // directory response re-enters it under its original slot.
        if (next == requests.end() || (it->second.type && it->second.id < next->second.id))
            next = it;
    }
    auto transfer = [&](auto it) {
        auto& q = bank[bankIndex(it->second.addr)].queue;
        if (q.size() < 4) {
            q.push_back(it->second);
            requests.erase(it);
        }
    };
    if (textureReq != requests.end() && (walkReq == requests.end() ||
            bankIndex(walkReq->second.addr) != bankIndex(textureReq->second.addr)))
        transfer(textureReq);
    if (walkReq != requests.end()) transfer(walkReq);
    for (auto& b : bank) if (!b.active && !b.queue.empty() && b.available <= d) {
        b.current = b.queue.front();
        b.queue.pop_front();
        b.current.time = d + 9;
        b.active = true;
    }
    if (busFree > d) return;
    int best = -1, priority = -1, contenders = 0;
    bool demandPending = false;
    for (int j = 0; j < 4; ++j) {
        int i = (busTurn + j) & 3;
        const auto& b = bank[i];
        if (!b.active || b.current.time > d) continue;
        int p = b.current.type ? (walkBurst < 2 ? 3 : 1) : (miss[b.current.id].prefetch ? 0 : 2);
        if (p == 2) demandPending = true;
        if (p > priority) {
            best = i;
            priority = p;
            contenders = 1;
        } else if (p == priority) ++contenders;
    }
    if (best < 0) return;
    auto& b = bank[best];
    auto t = b.current;
    b.active = false;
    b.available = d + (t.type ? 5 : 6);
    // A win against another class does not consume a round-robin turn.
    if (contenders > 1) busTurn = (best + 1) & 3;
    busFree = d + (t.type ? 3 : 4);
    walkBurst = t.type && demandPending ? std::min(3, walkBurst + 1) : 0;
    responses.emplace(d + 4, t);
}

void Sampler::accumulate(int d) {
    int chosen[2] = {-1, -1};
    for (int i = 0; i < 12; ++i) {
        auto& e = table[i];
        if (!e.active) continue;
        int mask = e.sample.pass[e.pass].mask[e.lane];
        bool ok = true;
        for (int k = 0; k < 4; ++k) if ((mask >> k & 1) && e.times[k] > d) ok = false;
        if (!ok) continue;
        if (e.pass + 1 < e.sample.n) {
            if (e.left || d < e.ready) continue;
            recirc.emplace_back(d + 3, i);
            ++e.pass;
            e.active = false;
        } else if (chosen[i / 6] < 0) chosen[i / 6] = i;
    }
    if (accumulatorFree > d) return;
    int s = chosen[blend] >= 0 ? blend : 1 - blend;
    if (chosen[s] < 0) return;
    if (chosen[1 - s] >= 0) blend = 1 - s;
    Entry& e = table[chosen[s]];
    bool q = e.sample.quad;
    int extra = e.sample.mode == 3 ? 2 * (e.sample.n - 1) : 0;
    accumulatorFree = d + extra + 1;
    returns[s].push_back({d + 5 + extra, e.sample.tag, e.lane});
    if (++e.lane == (q ? 4 : 1)) {
        e.active = false;
        if (e.sample.n > 1) --credits;
    }
}

void Sampler::tick(int d) {
    released = -1;
    // Texture fills and completed walks have independent return links.
    // Backpressure on one link cannot prevent the other from draining.
    bool fillUsed = false, walkUsed = false;
    for (auto it = responses.begin(); it != responses.end() && it->first <= d; ) {
        auto t = it->second;
        bool& used = t.type == Texture ? fillUsed : walkUsed;
        if (used) {
            ++it;
            continue;
        }
        used = true;
        if ((t.type == Texture && fills.size() >= 4) ||
            (t.type == Page && demand[walk[t.id].stream()].size() >= demandCapacity)) {
            ++it;
            continue;
        }
        it = responses.erase(it);
        if (t.type == Texture) fills.push_back(t.id);
        else {
            auto req = walk[t.id];
            int tile = req.block.tile;
            if (t.type == DirectoryRead) {
                directory.install(tile >> 6);
                schedule(d, 0x10000 | tile, Page, t.id);
            } else {
                walking[t.id] = false;
                released = t.id;
                tlb.install(tile);
                req.time = d + 1;
                enqueue(req);
            }
        }
    }
    expand(d);
    translate(d);
    cache(d);
    memory(d);
    accumulate(d);
}
}
