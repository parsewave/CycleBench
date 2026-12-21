#pragma once
#include "common.h"

namespace conv {
struct Scrubber {
    U timer=0, target=0, busy=0, defer=0;
    bool blocks(U bank, const Timing& t) const {
        return bank==target%4 && (busy || defer==t.maxDefer);
    }
    void advance(const Timing& t, U occupied, U dirty) {
        timer=(timer+1)%t.scrubPeriod;
        if (busy) {
            if (!--busy) target=(target+1)%32;
        } else if (!timer || defer) {
            if ((occupied>>(target%4))&1) defer=std::min(t.maxDefer,defer+1);
            else {
                // Acquisition consumes the first cycle of the parity check.
                busy=(((dirty>>target)&1) ? t.dirtyLock : t.cleanLock)-1;
                defer=0;
            }
        }
    }
};

struct Accumulator {
    std::optional<Tap> writeback[4];
    U ram[32]{}, pending=0, dirty=0;
    U upstream[2]{}, inflight[2]{};
    unsigned finishPriority=0, priority[4]{};
    std::deque<Tap> backlog;
    bool urgent=false;
    U admissionPhase=0;
    Scrubber scrub;

    bool eligible(const Timing& t, const Tap& x, bool reserved) const {
        if (x.last && (backlog.size()+reserved>=24 || (backlog.size()>=t.limitAt && admissionPhase)))
            return false;
        if (x.zero) return !reserved;
        U bank=x.slot()%4;
        if (scrub.blocks(bank,t)) return false;
        if (x.first) return !((pending>>x.slot())&1);
        return !writeback[bank] || writeback[bank]->last;
    }

    // Only the two old skid heads compete. Every admitted last tap reserves
    // a FIFO entry, even though its writeback arrives on the next clock.
    void advance(const Timing& t, std::optional<Tap> (&heads)[2], bool popped) {
        U occupied=0, before=dirty;
        std::optional<Tap> push;
        for (U b=0; b<4; ++b) {
            auto& w=writeback[b];
            if (!w) continue;
            occupied|=1u<<b;
            if (w->last) push=w;
            else ram[w->slot()]=w->sum;
        }
        for (auto& h:heads) if (h && !eligible(t,*h,bool(push))) h.reset();
        if (heads[0] && heads[1]) {
            auto& a=*heads[0];
            auto& b=*heads[1];
            if (a.last && b.last) {
                heads[1-finishPriority].reset();
                finishPriority^=1;
            } else if (!a.zero && !b.zero && a.slot()%4==b.slot()%4) {
                auto& p=priority[a.slot()%4];
                heads[1-p].reset();
                p^=1;
            }
        }
        for (auto& w:writeback) w.reset();
        for (auto& h:heads) if (h) {
            if (h->zero) push=h;
            else {
                U slot=h->slot(), bank=slot%4;
                occupied|=1u<<bank;
                if (!h->first) h->sum+=ram[slot];
                if (h->last) pending|=1u<<slot;
                else if (h->first) dirty|=1u<<slot;
                writeback[bank]=h;
            }
        }
        if (backlog.size()>=t.urgentHigh) urgent=true;
        if (backlog.size()<=t.urgentLow) urgent=false;
        admissionPhase=backlog.size()>=t.limitAt ? (admissionPhase+1)%t.admitPeriod : 0;
        if (popped) {
            auto& h=backlog.front();
            --upstream[h.engine];
            if (!h.zero) {
                pending&=~(1u<<h.slot());
                dirty&=~(1u<<h.slot());
            }
            backlog.pop_front();
        }
        if (push) backlog.push_back(*push);
        scrub.advance(t,occupied,before);
    }
};

struct VectorUnit {
    struct Pixel { U lane, k, word; };
    struct Chain {
        U group=0, mode=0, line=0, age=0;
        std::vector<Pixel> pixels;
        bool matches(const Tap& h) const {
            return h.group==group && h.mode==mode && h.address/8==line;
        }
        void append(const Tap& h) {
            line=h.address/8;
            mode=h.mode;
            group=h.group;
            U word=h.sum;
            if (mode) {
                int32_t biased=int32_t(word+(group^0x15)-32);
                word=biased<0 ? 0 : U(biased)/4;
                if (mode==2) word=std::min(word,255u);
            }
            pixels.push_back({h.address%8,h.k,word});
        }
    } chain[2];
    std::deque<Store> skid;
    U priority=0, owner=0, remaining=0;

    struct Step {
        bool popped=false, active=false;
        std::vector<Pixel> committed[2];
    };
    Step advance(const Timing& t, const Accumulator& acc, const bool (&drain)[2],
                 bool permit, bool sent) {
        Step step;
        bool flush[2]{};
        auto head=acc.backlog.empty() ? nullptr : &acc.backlog.front();
        for (U e=0; e<2; ++e) {
            auto& c=chain[e];
            bool change=head && head->engine==e && !c.matches(*head);
            if (c.pixels.empty()) continue;
            flush[e]=change || drain[e] || c.pixels.size()==4 || c.age>=t.vectorAge ||
                     (acc.urgent && c.pixels.size()>=t.eagerWords);
            ++c.age;
        }
        bool room=skid.size()<2;
        if (sent) skid.pop_front();
        if (!room) return step;
        step.popped=head && !flush[head->engine] && !(remaining && owner==head->engine);
        if (permit && !remaining && (flush[0] || flush[1])) {
            owner=flush[priority] ? priority : 1-priority;
            priority=1-owner;
            U mode=chain[owner].mode;
            remaining=mode==0 ? t.passCycles : mode==1 ? t.reluCycles : t.quantCycles;
        }
        if (permit && remaining) {
            step.active=true;
            if (!--remaining) {
                auto& c=chain[owner];
                Store out{c.line,0,{}};
                for (auto& p:c.pixels) {
                    out.mask|=1u<<p.lane;
                    out.data[p.lane]=p.word;
                }
                skid.push_back(out);
                step.committed[owner].swap(c.pixels);
                c.age=0;
            }
        }
        if (step.popped) chain[head->engine].append(*head);
        return step;
    }
};
} // namespace conv
