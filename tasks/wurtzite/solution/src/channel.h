#pragma once
#include "mitigation.h"

namespace vp {
// The channel reserves absolute deadlines on the same clock as retirement.
// Each cycle issues at most one command against the pre-admission queue.
struct Channel {
    const Timing& p;
    explicit Channel(const Timing& timing) : p(timing) { queue.reserve(8); }
    std::vector<U> words = std::vector<U>(2 * aperture);
    Mitigation tracker;
    using Alerts = std::array<Mitigation::Flags, 4>;
    enum Command { NOP, ACT, PRE, RD, WR, REFAB, REFPB, RFM, PDE, PDX, PREA };
    struct Transaction {
        U src, addr, we, be;
        std::array<U,4> data;
        int arrival, beat = 0;
        int bank() const { return (addr >> 6) & 3; }
        int row() const { return addr >> 8; }
        int line() const { return addr >> 2; }
    };
    struct Bank {
        int row = -1;
        int rcd = 0, ras = 0, rp = 0, rtp = 0, wr = 0, rfc = 0, rfm = 0;
        int last_use = 0;
        bool clear(int t) const { return t >= std::max({rp,rfc,rfm}); }
        bool closable(int t) const { return row >= 0 && t >= std::max({ras,rtp,wr}); }
    };
    struct Group { int ccd = 0, rrd = 0, wtr = 0; };
    struct Delivery { int at; U src, address, data, be; };
    struct Selection {
        Command cmd;
        int bank = 0, index = -1;
    };
    std::array<Bank,4> banks{};
    std::array<Group,2> group{};
    Group bus;
    std::array<int,4> window{};
    std::vector<Transaction> queue;
    std::vector<Delivery> flight;
    std::array<U,4> assembly{};
    U line = 0;
    int buffered = 0, pointer = 0, owner = -1;
    int rtw = 0, wake = 0, idle = 0;
    int debt = 0, partial = 0, cursor = 0;
    bool prefer_write = false, draining = false, asleep = false;

    bool quiet() const { return queue.empty() && buffered != 4 && flight.empty(); }

    bool idle_now(int time, bool forced) const {
        return queue.empty() && flight.empty() && !asleep && !draining &&
               !forced && time >= wake &&
               std::all_of(banks.begin(), banks.end(), [time](const Bank& b) {
                   return b.row < 0 && b.clear(time);
               });
    }

    Selection select(int time, const Alerts& alerts, bool forced, bool may_sleep) const {
        const int n = int(queue.size());
        const int locked = owner < 0 ? -1 : queue[owner].bank();
        auto critical = [&](int b){ return alerts[b].critical; };
        auto unused = [&](int b){ return std::min(63, time - 1 - banks[b].last_use); };
        // Rank wake and panic drain are absolute barriers.
        if (time<wake) return {NOP};
        if (asleep) return {n || draining || forced ? PDX : NOP};
        if (draining) {
            bool open = false, clear = true;
            for (const Bank &b : banks) {
                if (b.row>=0) {
                    if (!b.closable(time)) return {NOP};
                    open = true;
                }
                clear &= b.clear(time);
            }
            return {open ? PREA : clear ? REFAB : NOP};
        }
        auto old = [&](int i){return std::min(127, time - 1 - queue[i].arrival) >= p.AgeStarve;};
        auto hit = [&](int i){return queue[i].row() == banks[queue[i].bank()].row;};
        std::array<bool,4> hot{}, pending{}, reserved{};
        // Scan backward so the oldest request decides the reservation.
        for (int i=n-1; i>=0; --i) {
            int b = queue[i].bank();
            hot[b] |= hit(i);
            pending[b] |= old(i);
            reserved[b] = old(i) && !hit(i) && b!=locked && banks[b].row>=0;
        }
        // Forced mitigation, per-bank refresh, then soft mitigation.
        for (int tier=0; tier<3; ++tier) for (int k=0; k<4; ++k) {
            int b = (cursor+k)%4;
            if (banks[b].row >= 0) {
                if (!tier && critical(b) && banks[b].closable(time)) return {PRE,b};
            } else if (banks[b].clear(time)) {
                if (!tier && critical(b)) return {RFM,b};
                if (tier==1 && debt>0 && !critical(b)) return {REFPB,b};
                if (tier==2 && !pending[b] && !critical(b) && alerts[b].request)
                    return {RFM,b};
            }
        }

        auto open_ok = [&](int b){
            return banks[b].clear(time) && time>=std::max({group[b/2].rrd,bus.rrd,window.front()});
        };
        auto column_ok = [&](int i){
            int b = queue[i].bank();
            if (time<std::max({group[b/2].ccd,bus.ccd,banks[b].rcd})) return false;
            return queue[i].we ? time>=rtw : time>=std::max(bus.wtr,group[b/2].wtr);
        };
        auto column = [&](int i){
            return Selection{queue[i].we?WR:RD,queue[i].bank(),i};
        };
        // A preempted four-word burst can reopen its bank.
        if (owner>=0 && !critical(locked)) {
            if (hit(owner) && column_ok(owner)) return column(owner);
            if (banks[locked].row<0 && open_ok(locked)) return {ACT,locked,owner};
        }

        // Build lists in FCFS order. A promotion can reserve a direction
        // or activation path before the target's timing fence expires.
        struct Candidates {
            std::array<int, 8> list{};
            int size = 0;
            void push_back(int i) { list[size++] = i; }
            auto begin() const { return list.begin(); }
            auto end() const { return begin() + size; }
            bool empty() const { return size == 0; }
            int front() const { return list.front(); }
        } hits, opens;
        int direction = -1;
        bool urgent_open = false;
        int close = -1, conflict = -1;
        for (int i=0; i<n; ++i) {
            const Transaction &x = queue[i];
            int b = x.bank();
            if (b==locked || critical(b)) continue;
            if (banks[b].row<0) {
                urgent_open |= old(i);
                if (open_ok(b)) opens.push_back(i);
            } else if (!hit(i)) {
                if (banks[b].closable(time)) {
                    if (reserved[b] && close<0) close = b;
                    if (!hot[b] && conflict<0) conflict = b;
                }
            } else if (!reserved[b] && owner<0) {
                if (std::any_of(queue.begin(),queue.begin()+i,[&](const Transaction &prior){
                    return prior.line()==x.line();
                })) continue;
                if (old(i) && direction<0) direction = int(x.we);
                if (column_ok(i)) hits.push_back(i);
            }
        }
        if (direction>=0) for (int i : hits)
            if (old(i) && int(queue[i].we)==direction) return column(i);
        if (close>=0) return {PRE,close};
        for (int i : opens) if (old(i)) return {ACT,queue[i].bank(),i};
        auto preferred = [&](const Candidates &list){
            for (int i : list) if (bool(queue[i].we)==prefer_write) return i;
            return list.front();
        };
        if (direction<0 && !hits.empty()) return column(preferred(hits));
        if (!urgent_open && !opens.empty()) {
            int i = preferred(opens);
            return {ACT,queue[i].bank(),i};
        }
        if (conflict>=0) return {PRE,conflict};
        auto can_close = [&](int b){
            return b!=locked && !critical(b) && !hot[b] && banks[b].closable(time);
        };
        if (debt>=p.RefSoft && can_close(cursor)) return {PRE,cursor};
        for (int b=0;b<4;b++)
            if (unused(b)>=p.OpenPageIdle && can_close(b)) return {PRE,b};
        return {idle>=p.PdIdleThresh && may_sleep ? PDE : NOP};
    }

    void issue(int time, Selection s, const Alerts& alerts) {
        const int b = s.bank;
        Bank& bank = banks[b];
        Group& g = group[b/2];
        if (s.cmd == ACT || s.cmd == RD || s.cmd == WR) bank.last_use = time;
        switch (s.cmd) {
        case ACT:
            bank.row = queue[s.index].row();
            tracker.activate(b, bank.row, p);
            bank.rcd = time + p.tRCD;
            bank.ras = time + p.tRAS;
            bus.rrd = time + p.tRRD_S;
            g.rrd = time + p.tRRD_L;
            std::rotate(window.begin(), window.begin()+1, window.end());
            window.back() = time + p.tFAW;
            break;
        case RD: case WR: {
            Transaction& x = queue[s.index];
            U address = x.addr + x.beat;
            bus.ccd = time + p.tCCD_S;
            g.ccd = time + p.tCCD_L;
            if (x.we) {
                int commit = time + p.tCWL;
                bank.wr = commit + p.tWR;
                bus.wtr = commit + p.tWTR_S;
                g.wtr = commit + p.tWTR_L;
                flight.push_back({commit, x.src, address, x.data[x.beat], x.be});
            } else {
                bank.rtp = time + p.tRTP;
                rtw = time + p.tRTW;
                flight.push_back({time + p.tCL, x.src, address, words[address], 0});
            }
            if (x.src == 2 && x.beat < 3) {
                ++x.beat;
                owner = s.index;
            } else {
                owner = -1;
                queue.erase(queue.begin() + s.index);
            }
            break;
        }
        case PRE: case PREA:
            for (int j = 0; j < 4; ++j) if (s.cmd == PREA || b == j) {
                banks[j].row = -1;
                banks[j].rp = time + p.tRP;
            }
            break;
        case REFAB:
            for (int j = 0; j < 4; ++j) {
                banks[j].rfc = time + p.tRFCab;
                tracker.relieve(j, p.RaaDecRef);
            }
            --debt;
            break;
        case REFPB:
            bank.rfc = time + p.tRFCsb;
            tracker.relieve(b, p.RaaDecRefPb);
            cursor = (b+1)%4;
            if (++partial == 4) { partial = 0; --debt; }
            break;
        case RFM:
            bank.rfm = time + p.tRFMsb + (alerts[b].paired ? p.tRFM_ext : 0);
            tracker.acknowledge(b, p);
            cursor = (b+1)%4;
            break;
        case PDE: asleep = true; break;
        case PDX: asleep = false; wake = time + p.tXP; break;
        case NOP: break;
        }
    }

    void admit(int time, const Offers& in, Returns& out, int space) {
        const int start = pointer;
        for (int k = 0; k < 3 && space; ++k) {
            U port = (start+k)%3;
            Transaction x{port, 0, 0, 15, {}, time};
            if (port < 2) {
                const auto& r = in.direct[port];
                if (!r.valid) continue;
                x.addr = aperture + r.word();
                x.we = r.write;
                x.be = r.mask;
                x.data[0] = r.data;
                out.accepted[port] = true;
            } else if (buffered == 4) {
                x.we = 1;
                x.data = assembly;
                x.addr = line*4;
                buffered = 0;
            } else {
                if (!in.refill) continue;
                x.addr = *in.refill * 4;
                out.accepted[2] = true;
            }
            queue.push_back(x);
            --space;
            pointer = (port+1)%3;
        }
        if (out.tookBeat) {
            if (!buffered) line = in.eviction->line;
            assembly[buffered++] = in.eviction->data;
        }

        // Hysteresis samples the resulting queue, counting whole lines once.
        int nw = std::count_if(queue.begin(), queue.end(),
                               [](const Transaction& x){ return x.we != 0; });
        bool reads = nw < int(queue.size());
        if (nw >= p.WrHiWater || (!reads && nw)) prefer_write = true;
        else if (reads && nw <= p.WrLoWater) prefer_write = false;
    }

    Returns advance(int time, const Offers& in) {
        auto alerts = tracker.observe(p);
        bool forced = std::any_of(alerts.begin(), alerts.end(),
                                  [](auto f){ return f.critical; });
        bool may_sleep = idle_now(time, forced);
        Selection s = select(time, alerts, forced, may_sleep);
        int space = 8 - int(queue.size());
        Returns out{};
        out.tookBeat = buffered < 4 && in.eviction.has_value();
        idle = may_sleep && s.cmd == NOP ? std::min(idle+1, 63) : 0;

        // RD samples the array at issue. WR changes it on commit.
        issue(time, s, alerts);
        for (auto it = flight.begin(); it != flight.end();) {
            if (it->at != time) { ++it; continue; }
            if (it->be) {
                auto& w = words[it->address];
                w = merge(w, it->data, it->be);
            } else out.data[it->src] = it->data;
            it = flight.erase(it);
        }
        admit(time, in, out, space);
        if (time % p.tREFI == 0) debt = std::min(7, debt + 1);
        if (debt >= p.RefPanic) draining = true;
        else if (debt <= p.RefResume) draining = false;
        return out;
    }
};
}
