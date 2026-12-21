#include "sampler.h"

namespace texture {
// The scheduler uses the cycle of an uncontended cache probe as its
// reference. Fixed link delays are folded into the times of the events.
void Sampler::accept(const Request& r) {
    for (int i=r.stream*6; i<r.stream*6+6; ++i) {
        auto& s=slots[i];
        if (s.valid || s.nextLane>r.issue) continue;
        s.req=r;
        s.valid=true; s.active=false;
        s.pass=0; s.start=r.issue;
        input[r.stream].push_back(i);
        return;
    }
}

void Sampler::dispatch(int t) {
    if (t<frontFree) return;
    int id=-1;
    for (int j=0; j<12; ++j) {
        auto& s=slots[j];
        if (s.valid && s.pass && !s.active && s.start<=t &&
            (id<0 || s.start<slots[id].start)) id=j;
    }
    // Reserve a credit for any request which will have to come back
    // through this port. Discharge it when the last pass is launched.
    auto available=[&](int k) {
        if (input[k].empty()) return false;
        const Slot& s=slots[input[k].front()];
        return s.req.sample.taps==1 || credits>0;
    };
    bool a=available(0), b=available(1);
    bool fresh=(a||b) && (id<0 || recirculated>=3);
    int stream=a && b ? ingress : int(b);
    bool p0=ingressPressure(0), p1=ingressPressure(1);
    if (a && b && p0!=p1) stream=p1;
    if (fresh) id=input[stream].front();
    if (id<0 || (t==frontFree && slots[id].start>ahead)) return;
    if (fresh) {
        if (a && b) ingress=1-stream;
        input[stream].pop_front();
        if (slots[id].req.sample.taps>1) --credits;
        recirculated=0;
    } else {
        ++recirculated;
        if (slots[id].pass+1==slots[id].req.sample.taps) ++credits;
    }
    auto& s=slots[id];
    s.active=true; s.lane=0;
    const auto& p=s.req.sample.pass[s.pass];
    // The expander can accept the following request while splitting.
    // The drain still supplies at most one block on each clock.
    int split=(p.count==4 ? 2 : p.count-1);
    for (int i=1; i<p.count; ++i) if (p.blocks[i].tile!=p.blocks[0].tile) {
        split+=2; break;
    }
    for (int i=0; i<p.count; ++i) {
        s.data[i]=inf;
        int when=t+split+i;
        if (!expand.empty()) when=std::max(when,expand.back().time+1);
        expand.push_back({id,i,when,p.blocks[i],p.mip});
    }
    ahead=t+1; frontFree=t+split+1;
}

void Sampler::complete(const Fetch& f,int t) {
    if (f.id>=0) slots[f.id].data[f.part]=t;
}
void Sampler::enqueue(Memory m) {
    int b=(m.addr^(m.addr>>4))&3;
    // Walk reads and texture requests travel through different links.
    // Insert at the projected arrival cycle, retaining order on ties.
    auto& q=banks[b].queue;
    auto it=q.end();
    while (it!=q.begin() && (it-1)->time>m.time) --it;
    q.insert(it,m);
}

void Sampler::translate(int t) {
    // A page completion can forward a translation to the next lookup.
    // Requests already in the walker keep their own return and timing.
    for (auto it=returns.begin(); it!=returns.end();) {
        if (it->time>t) {
            if (it->time==t+1 && it->type==1 && walkers<4) tlb.fill(it->fetch.block.tile);
            ++it; continue;
        }
        auto f=it->fetch;
        if (it->type!=2 && demand[f.id/6].size()>=6) { ++it; continue; }
        if (it->type==2) {
            dirs.fill(f.block.tile>>6);
        } else {
            tlb.fill(f.block.tile);
            if (--walkers==3) walkFree=t+2;
            f.time=t;
            demand[f.id/6].push_back(f);
            observe(f,t);
        }
        it=returns.erase(it);
    }
    if (expand.empty() || expand.front().time>t) return;
    Fetch f=expand.front();
    auto b=f.block;
    if (b.zero) complete(f,t+9);
    else {
        bool virt=cfg.surf[b.tile>>11]&1;
        if (t<walkFree || (!virt && t<bypassFree)) return;
        if (virt) bypassFree=t+2;
        if (virt && !tlb.contains(b.tile)) {
            if (walkers==4) return;
            ++walkers;
            int key=b.tile>>6;
            if (dirs.contains(key)) enqueue({65536+b.tile,t+1,1,f});
            else enqueue({98304+key,t+3,2,f});
        } else {
            if (demand[f.id/6].size()>=6) return;
            f.time=t+virt;
            demand[f.id/6].push_back(f);
            observe(f,t);
        }
    }
    expand.pop_front();
}

void Sampler::observe(const Fetch& f,int t) {
    auto b=f.block;
    int surf=b.tile>>11;
    auto& h=history[(f.id/6)*8+2*surf+(f.mip&1)];
    int dx=b.x-h.x, dy=b.y-h.y;
    if (h.valid && (dx || dy)) {
        if (dx==h.dx && dy==h.dy) h.confidence=std::min(3,h.confidence+1);
        else h.confidence=h.confidence ? h.confidence-1 : 1;
        h.dx=dx; h.dy=dy;
        if (h.confidence>=2 && prefetch.size()<4) {
            int x=b.x+dx,y=b.y+dy,dim=std::max(1,64>>f.mip);
            int tile=(surf<<11)|(f.mip<<8)|((y&60)<<2)|((x&63)>>2);
            if (x>=0 && y>=0 && x<dim && y<dim && !cfg.zero(tile)) {
                if (!(cfg.surf[surf]&1) || tlb.contains(tile,false)) {
                    int a=(cfg.phys(tile)<<4)|((y&3)<<2)|(x&3);
                    prefetch.push_back({-1,0,t+2,{x,y,tile,a,false},f.mip});
                }
                // The staged parent has its own mask and translation. It
                // can hit in the TLB even if the spatial probe missed.
                x/=2; y/=2;
                int parent=(surf<<11)|((f.mip+1)<<8)|((y>>2)<<4)|(x>>2);
                if (f.mip<7 && !cfg.zero(parent) &&
                    (!(cfg.surf[surf]&1) || tlb.contains(parent,false))) {
                    int addr=(cfg.phys(parent)<<4)|((y&3)<<2)|(x&3);
                    prefetch.push_back({-1,0,t+3,{x,y,parent,addr,false},f.mip+1});
                }
            }
        }
    }
    h.x=b.x; h.y=b.y; h.valid=true;
}

int Sampler::cacheSet(int a) const {
    int lo=((a>>3)&32)|((a<<1)&24)|((a>>2)&4)|(a&3);
    int hi=((a>>9)&56)|((a>>14)&6)|((a>>9)&1);
    return lo^hi;
}

void Sampler::access(const Fetch& f,int t) {
    int a=f.block.addr;
    for (auto& w:cache[cacheSet(a)]) if (w.addr==a) {
        if (f.id>=0) w.age=0;
        complete(f,t+11);
        return;
    }
    // A full merge list applies backpressure to the demand queue.
    for (auto& m:miss) if (m.addr==a) {
        if (f.id>=0) {
            if (m.clients.size()<4) m.clients.push_back(f);
            else demand[f.id/6].push_front(f);
        }
        tagFree=t+1;
        return;
    }
    for (auto& m:miss) if (m.addr<0) {
        m.addr=a; m.mip=f.mip;
        if (f.id>=0) m.clients.push_back(f);
        enqueue({a,t,0,f});
        return;
    }
    if (f.id>=0) demand[f.id/6].push_front(f);
}

void Sampler::cacheStep(int t) {
    if (t<tagFree) return;
    if (!fills.empty() && fills.front().time<=t && fanFree<=t) {
        int a=fills.front().addr;
        fills.pop_front();
        for (auto& m:miss) if (m.addr==a) {
            auto& row=cache[cacheSet(a)];
            Way *victim=nullptr;
            for (auto& w:row) if (w.addr<0 || w.addr==a) { victim=&w; break; }
            while (!victim) {
                for (auto& w:row) if (w.age>=3) { victim=&w; break; }
                if (!victim) for (auto& w:row) ++w.age;
            }
            *victim={a,m.clients.empty() ? 3 : (m.mip>0 ? 1 : 2)};
            int n=0;
            for (auto& f:m.clients) complete(f,t+11+n++);
            fanFree=t+n;
            tagFree=t+std::max(2,n+1);
            m.addr=-1; m.clients.clear();
            break;
        }
        return;
    }
    bool a=!demand[0].empty() && demand[0].front().time<=t;
    bool b=!demand[1].empty() && demand[1].front().time<=t;
    if (a || b) {
        int k=a && b ? cacheTurn : int(b);
        if (a && b) {
            bool p0=cachePressure(0), p1=cachePressure(1);
            if (p0!=p1) k=p1;
            else cacheTurn=1-k;
        }
        Fetch f=demand[k].front();
        demand[k].pop_front();
        tagFree=t+2;
        access(f,t);
    } else if (!prefetch.empty() && prefetch.front().time<=t && nextProbe<=t) {
        Fetch f=prefetch.front();
        prefetch.pop_front();
        tagFree=t+2;
        access(f,t); nextProbe=t+3;
    }
}

void Sampler::memoryStep(int t) {
    if (t<busFree) return;
    // Scan the ready banks in rotating order. The walk arbiter starts
    // one bank ahead of the fill arbiter. Consecutive walk grants are
    // bounded while data is waiting for the bus.
    int walk=-1, data=-1, walkCount=0, dataCount=0;
    for (int j=0; j<4; ++j) {
        int i=(turn+j)&3;
        const auto& b=banks[i];
        if (b.queue.empty()) continue;
        int when=std::max(b.next,b.queue.front().time);
        if (when>t) continue;
        if (b.queue.front().type) {
            if (walk<0) walk=i;
            ++walkCount;
        } else {
            if (data<0 || i==((turn+3)&3)) data=i;
            ++dataCount;
        }
    }
    int winner=(walk>=0 && (data<0 || burst<3)) ? walk : data;
    if (winner<0) return;
    auto& b=banks[winner];
    auto m=b.queue.front(); b.queue.pop_front();
    if ((m.type ? walkCount : dataCount)>1) turn=(winner+2)&3;
    burst=(m.type && data>=0) ? burst+1 : 0;
    b.next=t+(m.type ? 14 : 15);
    busFree=t+(m.type ? 3 : 4);
    if (!m.type) {
        m.time=t+13;
        fills.push_back(m);
    } else {
        if (m.type==2) enqueue({65536+m.fetch.block.tile,t+13,1,m.fetch});
        m.time=t+(m.type==2 ? 13 : 14);
        returns.push_back(m);
    }
}

void Sampler::finish(int t) {
    // Non-final passes recirculate as a unit. On the final pass each
    // lane depends only on its own footprint, so blending can overlap
    // outstanding misses for later lanes.
    int candidates[2]={-1,-1};
    for (int i=0; i<12; ++i) {
        auto& s=slots[i];
        if (!s.valid || !s.active) continue;
        auto& sm=s.req.sample;
        const Pass& p=sm.pass[s.pass];
        bool more=s.pass+1<sm.taps;
        int ready=0;
        for (int k=0; k<p.count; ++k)
            if (more || (p.needs[s.lane]&(1<<k))) ready=std::max(ready,s.data[k]);
        if (ready>t) continue;
        if (more) {
            s.start=t;
            s.active=false;
            ++s.pass;
        } else if (t>=s.nextLane && (candidates[i/6]<0)) candidates[i/6]=i;
    }
    int id=candidates[blend];
    if (id<0) id=candidates[1-blend];
    if (id<0 || t<accumulation) return;
    if (candidates[0]>=0 && candidates[1]>=0) blend^=1;
    auto& s=slots[id];
    bool quad=s.req.sample.quad;
    // Each additional anisotropic tap occupies two accumulator clocks.
    if (s.req.sample.mode==3) t+=2*s.pass;
    accumulation=t+1;
    s.nextLane=t+1;
    if (s.lane==0) *s.req.first=t+(quad ? 6 : 7);
    if (!quad || ++s.lane==4) {
        *s.req.done=t+(quad ? 6 : 7);
        s.nextLane=*s.req.done+1; s.valid=false;
    }
}

void Sampler::tick(int cycle) {
    int t=cycle-1;
    finish(t);
    dispatch(t);
    translate(t);
    cacheStep(t);
    memoryStep(t);
}
}
