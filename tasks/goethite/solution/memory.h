#pragma once
#include "common.h"

namespace conv {
struct Mover {
    struct Cursor {
        U base=0, stride=0, rows=0, left=0;
        U line(U width) const { return base+width-left; }
        void advance(U n, U width) {
            left-=n;
            if (!left) {
                base+=stride;
                --rows;
                left=width;
            }
        }
    } rd, wr;
    U width=0, owed=0, sending=0, readOffer=0, writeOffer=0;
    bool checkpoint=false;
    std::deque<Line> fifo;
    struct Offer {
        U src, dst, reads=0, writes=0;
        bool local=false, stream=false, accepted=false, started=false, commit=false;
    };
    Offer offer(bool urgent) const {
        Offer x{rd.line(width),wr.line(width)};
        U used=fifo.size();
        if (readOffer) x.reads=readOffer;
        else if (rd.rows && !owed && !urgent) x.reads=std::min({4u,rd.left,8-used});
        if (wr.rows && used) {
            if (x.dst<backing) x.local=true;
            else if (sending) x.stream=true;
            else x.writes=writeOffer ? writeOffer : std::min({4u,wr.left,used});
        }
        return x;
    }
    void advance(const Offer& x, std::deque<DmaDesc>& descriptors, Totals& totals) {
        checkpoint=false;
        if (!wr.rows && !descriptors.empty()) {
            auto d=descriptors.front();
            descriptors.pop_front();
            width=d.width;
            rd={d.src,d.srcStride,d.rows,width};
            wr={d.dst,d.dstStride,d.rows,width};
        }
        readOffer=x.reads;
        if (x.accepted) {
            rd.advance(x.reads,width);
            owed=x.reads;
            readOffer=0;
        }
        writeOffer=x.writes;
        if (x.started) {
            sending=x.writes;
            writeOffer=0;
        }
        if (x.commit) {
            for (U word:fifo.front()) totals.retire(2,word,1);
            checkpoint=totals.count[2]%interval==0;
            fifo.pop_front();
            wr.advance(1,width);
            if (sending) --sending;
        }
    }
};

struct Cache {
    struct Way {
        int tag=-1;
        U rank=0, owner=0;
        bool shared=false;
        Line data{};
    };
    using Set=std::array<Way,4>;
    Set sets[64];
    struct Bank {
        enum Phase { Free, Lookup, Send, Wait, Install } phase=Free;
        Retention power;
        U priority=0, delay=0;
        Read request;
        std::optional<Response> response;
        std::deque<Read> misses;
        Line buffer{};
        bool idle() const { return phase==Free && !response && !power.wake && misses.empty(); }
        void reply(const Line& line) {
            response=Response{request,line};
            phase=Free;
        }
        void install(Set& ways, const Timing& t) {
            Way* victim=nullptr;
            for (auto& w:ways) if (w.tag<0) { victim=&w; break; }
            if (!victim) for (auto& w:ways) if (w.rank==3) { victim=&w; break; }
            if (victim) {
                U rank=request.port==Port::Gather ? t.gatherRank : t.demandRank;
                *victim={int(request.line/64),rank,request.engine,false,buffer};
                reply(buffer);
            } else {
                for (auto& w:ways) {
                    if (!w.shared) ++w.rank;
                    w.shared=false;
                }
                delay=t.sweepCycles-1;
                phase=Install;
            }
        }
        // Hits can overlap the next lookup. A miss locks the bank through
        // all replacement passes and the installation clock.
        bool advance(U bank, Set& ways, const Timing& t, const Read* candidate,
                     bool replyReady, bool sent, const std::optional<Line>& fill) {
            bool up=power.ready();
            bool active=!idle() || candidate;
            power.update(active,active,true,t.cacheSleep,t.cacheWake);
            if (replyReady) response.reset();
            bool room=misses.size()<2;
            if (sent) misses.pop_front();
            bool accept=up && !response;
            if (delay) {
                --delay;
                return false;
            }
            switch (phase) {
            case Free: break;
            case Lookup:
                if (accept) {
                    auto found=std::find_if(ways.begin(),ways.end(),[&](const Way& way) {
                        return way.tag==int(request.line/64);
                    });
                    if (found==ways.end()) {
                        phase=Send;
                        accept=false;
                    } else {
                        found->rank=0;
                        found->shared|=found->owner!=request.engine;
                        reply(found->data);
                    }
                }
                break;
            case Send:
                if (room) {
                    misses.push_back({request.line,bank,Port::Fill});
                    phase=Wait;
                }
                return false;
            case Wait:
                if (!fill) return false;
                buffer=*fill;
                [[fallthrough]];
            case Install:
                install(ways,t);
                return false;
            }
            if (!candidate || !accept) return false;
            request=*candidate;
            priority=1-request.engine;
            phase=Lookup;
            delay=t.cacheHit-2;
            return true;
        }
    } banks[2];
};

// The single-port SRAM can accept another operation on its return clock.
struct Backing {
    Arbitration arb;
    U remaining=0;
    std::optional<Response> reply;
    int advance(const Timing& t, Memory& memory, const Read* (&sources)[5],
                const Store* store, bool urgent, std::vector<Response>& replies) {
        if (remaining && --remaining) return -1;
        if (reply) {
            replies.push_back(*reply);
            reply.reset();
        }
        U req=0;
        for (U j=0; j<4; ++j) if (sources[j] && sources[j]->line<external) req|=1u<<j;
        if (store && store->line<external) req|=16;
        bool priority=urgent && (req&16);
        int selected=priority ? 4 : arb.pick(req,5);
        if (selected<0) return -1;
        if (!priority) arb.grant(selected,5);
        if (selected==4) memory.write(store->line,store->mask,store->data);
        else {
            auto r=*sources[selected];
            reply=Response{r,memory.read(r.line)};
        }
        remaining=t.sramService;
        return selected;
    }
};
} // namespace conv
