#pragma once
#include "texture.h"
#include <algorithm>
#include <array>
#include <vector>
#include <deque>
#include <list>

namespace texture {
template<int N>
struct Associative {
    int keys[N]{};
    bool replace[N]{};
    void touch(int index) {
        for (int i=index+N;i>1;i>>=1) replace[i>>1]=!(i&1);
    }
    bool find(int key) {
        for (int i=0;i<N;++i) {
            if (keys[i]==key+1) {
                touch(i);
                return true;
            }
        }
        return false;
    }
    void insert(int key) {
        if (find(key)) return;
        int i=1;
        while (i<N) i=i*2+replace[i];
        i-=N;
        keys[i]=key+1;
        touch(i);
    }
};
struct CacheSet {
    int tag[4]{}, age[4]{};
    bool find(int a) {
        for (int i=0;i<4;i++) if (tag[i]==a+1) {
            age[i]=0;return true;
        }
        return false;
    }
    void insert(int a,int mip,bool prefetch) {
        int i=0;
        for (;i<4 && tag[i];++i) {}
        if (i==4) {
            while (*std::max_element(age,age+4)<3) for (int& v:age) ++v;
            i=std::find(age,age+4,3)-age;
        }
        tag[i]=a+1;
        age[i]=prefetch ? 3 : (mip ? 1 : 2);
    }
};
struct Transaction {
    Block block;
    int stream, time;
    int *remaining, *latest;
    bool prefetch() const {return !remaining;}
    int mip() const {return (block.tile>>8)&7;}
    int key() const {return block.tile>>6;}
    void complete(int t) const {
        if (!remaining) return;
        --*remaining;
        *latest=std::max(*latest,t);
    }
};
struct Miss {
    int address, mip, arrival;
    bool prefetch;
    std::vector<Transaction> clients;
};
enum Access { Read,Directory,Page };
struct MemoryOp {
    int address, time;
    Access kind;
    Transaction request;
    Miss* miss;
    int bank() const {return (address^(address>>4))&3;}
};
struct Observation {
    int x=0,y=0,dx=0,dy=0,confidence=0;
    bool valid=false;
};
class Storage {
    Associative<16> tlb;
    Associative<8> directory;
    CacheSet cache[64];
    std::list<Miss> misses;
    std::deque<Transaction> probes, demand[2], predicted;
    std::deque<MemoryOp> bank[4], walks;
    std::deque<std::pair<int,Transaction>> responses;
    std::deque<Miss*> fills;
    std::vector<std::pair<int,Transaction>> returns;
    int busFree=0, bankFree[4]{}, nextBank=0, walkCount=0, walkBurst=0;
    int portFree=0, cacheTurn=0, fanout=0, nextProbe=0;
    int prevBank=-1;
    Observation history[16];
    const U* config=nullptr;
    static int set(int a) {
        return (((a>>3)&32)|((a<<1)&24)|((a>>2)&4)|(a&3))
            ^(((a>>9)&56)|((a>>14)&6)|((a>>9)&1));
    }
    void enqueue(MemoryOp op) {
        auto& q=bank[op.bank()];
        auto i=q.end();
        while (i!=q.begin() && (i-1)->time>op.time) --i;
        q.insert(i,op);
    }
    void track(Transaction tr) {
        if (tr.prefetch()) return;
        int m=tr.mip(), s=tr.block.tile>>11;
        auto& h=history[tr.stream*8+2*s+(m&1)];
        int x=tr.block.x, y=tr.block.y;
        int dx=x-h.x,dy=y-h.y;
        if (h.valid && (dx||dy)) {
            if (dx==h.dx && dy==h.dy) h.confidence=std::min(3,h.confidence+1);
            else {h.dx=dx;h.dy=dy;h.confidence=1;}
            if (h.confidence>=2 && predicted.size()<4) {
                int side=std::max(1,64>>m), px=x+dx,py=y+dy;
                bool clamp=config[s]&2;
                px=clamp ? std::clamp(px,0,side-1) : px&(side-1);
                py=clamp ? std::clamp(py,0,side-1) : py&(side-1);
                int tx=px>>2, ty=py>>2;
                int tile=(s<<11)|(m<<8)|(ty<<4)|tx;
                bool zero=(config[16+8*s+ty/2]>>(tx+16*(ty&1)))&1;
                if (!zero && (!(config[s]&1) || tlb.find(tile))) {
                    int ph=(config[s]&1) ? int(config[8192+tile]) : tile;
                    Block b={tile,px,py,(ph<<4)|((py&3)<<2)|(px&3),false};
                    predicted.push_back({b,tr.stream,tr.time+3,nullptr,nullptr});
                }
            }
        }
        h.valid=true;h.x=x;h.y=y;
    }
    void translated(Transaction tr) {
        track(tr);
        demand[tr.stream].push_back(tr);
    }
    void translate(int t) {
        while (!walks.empty() && walks.front().time<=t) {
            auto w=walks.front();walks.pop_front();
            if (w.kind==Directory) {
                directory.insert(w.request.key());
                enqueue({0x10000|w.request.block.tile,t,Page,w.request,nullptr});
            } else {
                tlb.insert(w.request.block.tile);
                w.request.time=t+1;
                translated(w.request);
                --walkCount;
            }
        }
        if (probes.empty() || probes.front().time>t) return;
        Transaction tr=probes.front();
        if (tr.block.zero) {
            tr.complete(t-2);
        } else if (!(config[tr.block.tile>>11]&1)) {
            tr.time=t;
            translated(tr);
        } else if (tlb.find(tr.block.tile)) {
            tr.time=t+1;
            translated(tr);
        } else {
            if (walkCount==4) return;
            ++walkCount;
            bool hit=directory.find(tr.key());
            enqueue({hit ? 0x10000|tr.block.tile : 0x18000|tr.key(),t+3,
                    hit ? Page : Directory,tr,nullptr});
        }
        probes.pop_front();
    }
    void memory(int t) {
        if (t<busFree) return;
        int best=-1,priority=100;
        for (int k=0;k<4;++k) {
            int b=(nextBank+k)&3;
            auto& q=bank[b];
            if (q.empty() || std::max(bankFree[b],q.front().time)>t) continue;
            bool walk=q.front().kind!=Read;
            int rank=walk ? (walkBurst<3 ? 0 : 2) : (q.front().miss->prefetch ? 3 : 1);
            if (rank<priority) {best=b;priority=rank;}
        }
        if (best<0) return;
        MemoryOp op=bank[best].front();bank[best].pop_front();
        nextBank=(best+1)&3;
        prevBank=best;
        if (op.kind==Read) {
            bankFree[best]=t+15;
            busFree=t+4;
            walkBurst=0;
            op.miss->arrival=t+13;
            fills.push_back(op.miss);
        } else {
            bankFree[best]=t+14;
            busFree=t+3;
            ++walkBurst;
            op.time=t+13;
            walks.push_back(op);
        }
    }
    bool lookup(Transaction tr,int t) {
        int a=tr.block.a;
        if (cache[set(a)].find(a)) {
            tr.complete(t);return true;
        }
        for (auto& m:misses) if (m.address==a) {
            if (tr.prefetch()) return true;
            if (m.clients.size()>=4) return false;
            m.prefetch=false;
            m.clients.push_back(tr);
            return true;
        }
        if (misses.size()>=8) return false;
        misses.push_back({a,tr.mip(),0,tr.prefetch(),{}});
        auto& m=misses.back();
        if (!m.prefetch) m.clients.push_back(tr);
        enqueue({a,t,Read,tr,&m});
        return true;
    }
    void tags(int t) {
        if (t<portFree) return;
        if (!fills.empty() && fills.front()->arrival<=t) {
            auto* m=fills.front();fills.pop_front();
            cache[set(m->address)].insert(m->address,m->mip,m->prefetch);
            int ret=std::max(fanout,t);
            for (auto& tr:m->clients) tr.complete(ret++);
            fanout=ret;
            for (auto i=misses.begin();i!=misses.end();++i) {
                if (&*i==m) {misses.erase(i);break;}
            }
            portFree=t+2;
            return;
        }
        for (int k=0;k<2;k++) {
            int s=cacheTurn^k;
            auto& q=demand[s];
            if (!q.empty() && q.front().time<=t && lookup(q.front(),t)) {
                q.pop_front();cacheTurn=1-s;portFree=t+2;return;
            }
        }
        if (!predicted.empty() && predicted.front().time<=t && nextProbe<=t) {
            if (lookup(predicted.front(),t)) {
                portFree=t+2;
                nextProbe=t+4;
            }
            predicted.pop_front();
        }
    }
public:
    void submit(Transaction tr) { probes.push_back(tr); }
    void step(int t,const U* cfg) {
        config=cfg;
        translate(t);
        tags(t);
        memory(t);
    }
};
}
