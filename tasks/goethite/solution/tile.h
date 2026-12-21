#pragma once
#include "frontend.h"

namespace conv {
struct Thermal {
    enum Tier { Cool, Warm, Hot } tier=Cool;
    U heat=0;
    bool mac(U cycle, const Timing& t) const {
        return tier==Cool || cycle%(tier==Warm ? t.warmPeriod : t.hotPeriod)!=0;
    }
    bool vector(U cycle, const Timing& t) const { return tier!=Hot || cycle%t.hotPeriod!=0; }
    void advance(const Timing& t, U lanes, bool alu) {
        heat=std::clamp(int(heat+lanes+alu)-int(t.coolRate),0,1023);
        if (heat>=t.hotAt) tier=Hot;
        else if (tier==Hot && heat<=t.warmAt) tier=Warm;
        else if (tier==Cool && heat>=t.warmAt) tier=Warm;
        else if (tier==Warm && heat<=t.coolAt) tier=Cool;
    }
};

struct LoopBuffer {
    struct Kernel { U line, k; bool packed; U epoch; Line data; };
    std::deque<Kernel> recent;
    Line current{};
    bool hit=false, reloaded=false;
    U lock=0;
    void lookup(const TileDesc& d, U epoch) {
        reloaded=hit=false;
        if (!d.reuse) return;
        auto it=std::find_if(recent.begin(),recent.end(),[&](const Kernel& x) {
            return d.wt==x.line && d.k==x.k && d.packed==x.packed && (!x.packed || x.epoch==epoch);
        });
        if (it==recent.end()) return;
        current=it->data;
        hit=true;
        std::rotate(recent.begin(),it,it+1);
    }
    void reload(U epoch) {
        reloaded=true;
        // An epoch wrap must not resurrect stale compressed kernels.
        if (!epoch) for (auto& x:recent) if (x.packed) x.k=0;
    }
    void install(const TileDesc& d, U epoch) {
        if (lock && !--lock && !reloaded) {
            if (recent.size()==4) recent.pop_back();
            recent.push_front({d.wt,d.k,d.packed,epoch,current});
        }
    }
};

struct Tile {
    enum State { Idle, Start, Scan, Drain } state=Idle;
    TileDesc d{};
    Strided dense;
    Decoder decoder;
    Gather gather;
    LoopBuffer loop;
    Arbitration port;
    Retention mac;
    U pixel=0, tap=0, directSum=0, partial=0;
    bool second=false, hasProduct=false;
    std::optional<Tap> first, last;
    std::deque<Tap> skid;

    struct Offer {
        int source=-1;
        Read read{};
        bool accepted=false, wrote=false;
        bool valid() const { return source>=0; }
    };
    Offer offer(U engine, const Timing& t) const {
        std::optional<Read> a=gather.request(engine), i, w;
        if (dense.rows && !dense.acts.full())
            a=Read{dense.cursor/8,engine,Port::Stride,dense.acts.tail()};
        if (gather.lines && !gather.indices.full())
            i=Read{gather.next,engine,Port::Index,gather.indices.tail()};
        if (dense.weightCount && !dense.weights.full())
            w=Read{dense.weightLine,engine,Port::Dense,dense.weights.tail()};
        if (decoder.request(t)) w=Read{decoder.next,engine,Port::Packed,decoder.refills.tail()};
        int src=port.pick(U(bool(a)) | (U(bool(i))<<1) | (U(bool(w))<<2),3);
        if (src<0) return {};
        return {src,src==0 ? *a : src==1 ? *i : *w};
    }
    void receive(const Response& r) {
        switch (r.read.port) {
        case Port::Stride: dense.acts.receive(r); break;
        case Port::Dense: dense.weights.receive(r); break;
        case Port::Gather: gather.slots[r.read.slot].data=r.data; break;
        case Port::Index: gather.indices.receive(r); break;
        case Port::Packed: decoder.refills.receive(r); break;
        default: assert(false);
        }
    }
    bool directWrite() const { return d.direct && last && last->last; }
    U result() const { return last->sum+(last->first ? 0 : directSum); }
    bool drained() const {
        return !first && !last && !loop.lock && dense.acts.q.empty() && dense.weights.q.empty()
            && gather.idle() && decoder.idle();
    }
    struct Operands {
        U weight=0, count=0;
        int products[4]{};
        bool valid=false;
    };
    Operands peek(U distance, bool replay) const {
        Operands pair;
        auto a=d.gather ? gather.peek(distance) : dense.acts.peek(distance);
        if (!a || tap+distance>=d.k) return pair;
        std::optional<U> w;
        if (replay) {
            if (tap+distance<8) w=loop.current[tap+distance];
        } else if (d.packed) {
            if (distance<decoder.output.size()) w=decoder.output[distance];
        } else w=dense.weights.peek(distance);
        if (!w) return pair;
        pair.valid=true;
        pair.weight=*w;
        for (U j=0; j<32; j+=8) {
            int product=int8_t(*a>>j)*int8_t(*w>>j);
            if (product) pair.products[pair.count++]=product;
        }
        return pair;
    }

    // Reading the pipeline tail and observing skid capacity precede the
    // accumulator's dequeue. A blocked last beat freezes both stages.
    U advance(U engine, const Timing& t, const Offer& bus, bool permit, bool accFree,
              std::deque<TileDesc>& descriptors, Totals& totals) {
        bool pipe=!last || (d.direct ? !last->last || bus.wrote : skid.size()<2);
        bool finished=state==Drain && drained();
        bool capture=d.reuse && !pixel && !loop.hit && tap<8;
        bool replay=d.reuse && tap<8 && !capture;
        bool scanning=state==Scan && !loop.lock;
        Operands x=scanning ? peek(0,replay) : Operands{}, y;
        U take=0, lanes=0, sum=0;
        if (x.valid && !x.count) {
            if (!d.reuse || tap!=7) y=peek(1,replay);
            take=y.valid && !y.count ? 2 : 1;
            if (tap+take==d.k && !pipe) take=0;
        } else if (x.valid && mac.ready() && pipe && permit) {
            U begin=second ? 2 : 0;
            sum=second ? partial : 0;
            lanes=std::min(2u,x.count-begin);
            for (U j=0; j<lanes; ++j) sum+=U(x.products[begin+j]);
            second=begin+lanes<x.count;
            if (second) partial=sum;
            else take=1;
        }
        mac.update(lanes!=0,x.valid && x.count,state!=Idle,t.macSleep,t.macWake);
        bool end=take && tap+take==d.k;
        if (pipe) {
            if (last && d.direct) {
                directSum=result();
                if (bus.wrote) totals.retire(engine,directSum,d.k);
            } else if (last) skid.push_back(*last);
            last=first;
            first.reset();
            if (take && (x.count || end)) {
                first=Tap{engine,pixel,d.k,d.group,d.post,d.out+pixel*d.outStride,
                          sum,!hasProduct,end,!hasProduct && !x.count};
            }
        }

        port.grant(bus.source,3,bus.accepted);
        auto accepted=[&](Port p) { return bus.accepted && bus.read.port==p; };
        loop.install(d,decoder.epoch);
        if (decoder.advance(t,d.packed && !replay ? take : 0,accepted(Port::Packed)))
            loop.reload(decoder.epoch);
        gather.scan(d);
        if (accepted(Port::Index)) {
            gather.indices.reserve();
            ++gather.next;
            --gather.lines;
        }
        if (accepted(Port::Gather)) gather.slots[bus.read.slot].sent=true;
        if (accepted(Port::Stride) || accepted(Port::Dense)) dense.accept(d,bus.read.port);
        if (take) {
            if (capture) {
                loop.current[tap]=x.weight;
                if (take==2) loop.current[tap+1]=y.weight;
                if (tap+take==std::min(d.k,8u)) loop.lock=t.captureLock;
            }
            if (d.gather) gather.consume(take);
            else dense.acts.consume(take);
            if (!d.packed && !replay) dense.weights.consume(take);
            if (end) {
                tap=0;
                hasProduct=false;
                if (++pixel==d.h*d.w) state=Drain;
            } else {
                tap+=take;
                hasProduct|=x.count!=0;
            }
        }
        if (state==Start) {
            loop.lookup(d,decoder.epoch);
            dense.start(d,loop.hit);
            if (d.gather) gather.start(d);
            if (d.packed && !loop.hit) decoder.start(d);
            state=Scan;
        } else if (state==Idle && !descriptors.empty() && (!descriptors.front().direct || accFree)) {
            d=descriptors.front();
            descriptors.pop_front();
            pixel=0;
            state=Start;
        } else if (finished) state=Idle;
        return lanes;
    }
};
} // namespace conv
