#include "machine.h"
#include "sampler.h"

namespace texture {
namespace {
// An entry owns the completion times until retirement. The sampler can
// update them through its tag even if an earlier entry blocks retirement.
struct Entry {
    int op=0, dest=0, tag=0, due=0, first=0;
    Word value=0;
    int quadSources=0, readUntil=0, laneEnd=0;
    bool finished=false;
    bool scalar() const { return (tag&192)==64; }
};
struct Shader {
    int pc=0, next=2, head=0, size=0, last=0;
    bool halted=false;
    Entry rob[16]{};
    Word reg[16]{};
    Quad qr[8]{};
    Gradient grad;
    int vecFree=0, sampleFree=0;
    Entry& at(int i) { return rob[(head+i)&15]; }

    void retire(int t, int id, Output& out) {
        if (!size || !at(0).finished) return;
        Entry& e=at(0);
        Word& h=out.hash[id];
        h=(h^e.tag)*0x01000193u;
        for (int i=0; i<32; i+=8) h=(h^((e.value>>i)&255))*0x01000193u;
        head=(head+1)&15; --size;
        if (!(++out.ops[id]&127)) {
            if (out.count==1024) out.status=10;
            else {
                Word* r=out.words+3*out.count++;
                r[0]=(id<<16)+(out.ops[id]/128-1);
                r[1]=t-last; r[2]=h;
                last=t;
            }
        }
    }

    // Check the state *before* this edge writes results back. Scalar ALU
    // values can be bypassed. A long-latency writer owns its destination
    // until writeback, and a vector reader can chain after the first lane.
    bool eligible(Word w, int t) {
        int op=w>>26, d=(w>>22)&15, a=(w>>18)&15, b=(w>>14)&15;
        bool vec=op>=16 && op<=19;
        bool sample=op==20 || op==21;
        if ((vec && t<vecFree) || (sample && t<sampleFree)) return false;
        int reads=0;
        if (op<=7 || (op>=9 && op<=13) || op==15 || sample) reads|=1<<a;
        if (op<=4 || (op>=9 && op<=13) || op==15) reads|=1<<b;
        int write=(op<=10 || op==19 || op==20) && d ? 1<<d : 0;
        int qwrite=((op>=15 && op<=18) || op==21) ? 1<<d : 0;
        int qread=vec ? (1<<a) | (op!=19 ? 1<<b : 0) : 0;
        int slots=0;
        for (int i=0; i<size; ++i) {
            const auto& e=at(i);
            if (e.finished) continue;
            if (e.op<=8) {
                if ((op==9 || op==10) && e.scalar() && e.dest==d && e.due>t) return false;
                continue;
            }
            if (e.op>=11 && e.op<=14) continue;
            if (e.op==22) continue;
            if (op>=22) return false;
            if (e.scalar() && ((reads|write)&(1<<e.dest))) return false;
            if (e.op==10 && (op==10 || sample)) return false;
            if ((e.op>=16 && e.op<=19) && e.readUntil>t && (e.quadSources&qwrite)) return false;
            if (e.op==19 && op==19) return false;
            if (e.op==20 || e.op==21) ++slots;
            if (e.tag&128) {
                if (qwrite&(1<<e.dest)) return false;
                if ((qread&(1<<e.dest)) && t<=e.first) return false;
            }
        }
        return !sample || slots<6;
    }

    // Execution is in program order. Compute values here, but use the ROB
    // to control their visibility and to retain every intermediate digest
    // contribution even when later instructions write the same register.
    void issue(Word w, int t, int id, Sampler& sampler, const Config& cfg) {
        int op=w>>26, d=(w>>22)&15, a=(w>>18)&15, b=(w>>14)&15;
        int old=pc;
        pc=(pc+1)&1023;
        if (op==23) { halted=true; return; }
        Entry& e=at(size++);
        e={};
        e.op=op; e.dest=d;
        if (op>=16 && op<=19) e.quadSources=(1<<a) | (op!=19 ? 1<<b : 0);
        Word x=reg[a], y=reg[b], v=0;
        Quad q=0;
        int latency=3;
        next=t+1;
        switch (op) {
        case 0: v=x+y; break;
        case 1: v=x-y; break;
        case 2: v=x&y; break;
        case 3: v=x|y; break;
        case 4: v=x^y; break;
        case 5: v=x+(((w>>6)&4095)^2048)-2048; break;
        case 6: v=x<<((w>>6)&31); break;
        case 7: v=x>>((w>>6)&31); break;
        case 8: v=w<<10 & 0xffff0000u; break;
        case 9: v=x*y; break;
        case 10: v=grad.calculate(x,y); latency=2; break;
        case 11: case 12: case 13: case 14: {
            bool taken=op==11 ? x==y : op==12 ? x!=y : op==13 ? x<y : true;
            if (taken) {
                pc=op==14 ? w&1023 : (old+(w>>4))&1023;
                ++next;
            }
            v=(taken<<10)|pc;
            latency=1;
            break;
        }
        case 15: q=Quad(y)<<32 | x; latency=1; break;
        case 16: case 17: case 18:
            for (int k=0; k<64; k+=16) {
                Word l=(qr[a]>>k)&65535, r=(qr[b]>>k)&65535;
                Word z=op==16 ? l+r : l*r;
                if (op==18) z+=qr[d]>>k;
                q|=Quad(z&65535)<<k;
            }
            latency=op==16 ? 5 : 6;
            break;
        case 19:
            v=(((qr[a]>>48)^((qr[a]>>32)&65535))<<16) | ((qr[a]+(qr[a]>>16))&65535);
            latency=6;
            break;
        case 20: case 21: {
            Sample sample(cfg,grad,w,x);
            q=sample.result; v=Word(q);
            e.due=e.first=inf;
            sampler.accept({sample,id,t,&e.due,&e.first});
            sampleFree=t+2;
            break;
        }
        default: latency=1; break;
        }
        if (op>=16 && op<=19) {
            e.laneEnd=t+3;
            for (int i=0; i<size-1; ++i) {
                auto& source=at(i);
                if (source.op==21 && !source.finished && (e.quadSources&(1<<source.dest)))
                    e.laneEnd=std::max(e.laneEnd,source.due);
            }
            e.readUntil=vecFree=e.laneEnd+2;
            latency+=e.laneEnd-t-3;
        }
        if (op!=20 && op!=21) {
            e.due=t+latency;
            e.first=(op>=16 && op<=18) ? t+(op==16 ? 2 : 3) : e.due;
        }
        if ((op>=15 && op<=18) || op==21) {
            qr[d]=q; e.tag=192+d; e.value=Word(q)^Word(q>>32);
        } else if (op>=11 && op<=14) e.value=v;
        else if (d && op!=22) { reg[d]=v; e.tag=64+d; e.value=v; }
    }

    // A vector operation consumes one lane per cycle. The last lane can
    // arrive late on a split or multipass input. In that case the issue
    // unit stays occupied while the sampler finishes that request.
    void updateChaining(int t) {
        for (int i=0; i<size; ++i) {
            auto& e=at(i);
            if (e.laneEnd<inf) continue;
            int lastLane=t;
            for (int j=0; j<i; ++j) {
                auto& source=at(j);
                if (source.op==21 && !source.finished && (e.quadSources&(1<<source.dest)))
                    lastLane=std::max(lastLane,source.due);
            }
            if (lastLane<inf) {
                e.laneEnd=lastLane;
                e.readUntil=vecFree=lastLane+2;
                e.due=lastLane+(e.op==16 ? 2 : 3);
            }
        }
    }

    bool arbitrateWriteback(int t) {
        int winner=inf;
        auto priority=[](int op) {
            return op==20 ? 0 : op==9 ? 2 : op==10 ? 3 : op==19 ? 1 : 4;
        };
        for (int i=0; i<size; ++i) {
            auto& e=at(i);
            if (!e.finished && e.due==t+1 && e.scalar())
                winner=std::min(winner,priority(e.op));
        }
        bool freeze=false;
        for (int i=0; i<size; ++i) {
            auto& e=at(i);
            if (!e.finished && e.due==t+1 && e.scalar() && priority(e.op)>winner) {
                if (e.op<=8) freeze=true;
                else ++e.due;
            }
        }
        return freeze;
    }

    bool step(int t, int id, const Image& img, Sampler& sampler, Output& out) {
        updateChaining(t);
        const bool freeze=arbitrateWriteback(t);
        Word w=img.code[id][pc];
        // Leave the tail position free to distinguish a full circular
        // buffer. Retirement on this edge becomes visible on the next.
        bool canIssue=!halted && t>=next && size<15 && eligible(w,t);
        int pending=0;
        for (int i=0; i<size; ++i) {
            const auto& e=at(i);
            pending+=!e.finished && (e.op==20 || e.op==21);
        }
        // A fence drain is distinct from a blocked instruction. At the
        // cache, give priority to a stalled shader with multiple samples
        // outstanding after the compulsory issue gap.
        sampler.setPressure(id, pending && !canIssue && (w>>26)<22,
                            pending>=2 && t>=sampleFree);
        if (((w>>26)==20 || (w>>26)==21) && !sampler.canQueue(id)) canIssue=false;
        bool decode=canIssue && (!freeze || ((w>>26)>=16 && (w>>26)<=19));
        for (int i=0; i<size; ++i) {
            auto& e=at(i);
            if (freeze && e.op<=8 && e.due>t) ++e.due;
            if (e.due<=t) e.finished=true;
        }
        retire(t,id,out);
        if (decode) issue(w,t,id,sampler,img.config);
        // A vector launch can coincide with a scalar pipeline hold.
        if (decode && freeze) ++next;
        if (!canIssue && freeze && (w>>26)>=15 && (w>>26)<=19) next=t+2;
        return halted && size==0;
    }
};
}
Output run(const Image& image) {
    Shader shader[2];
    Sampler sampler(image.config);
    Output out;
    // Keep both retirement ports live on the overflow edge. Calling them
    // in stream order also orders simultaneous checkpoint records.
    for (int t=1; t<=limit; ++t) {
        sampler.tick(t);
        bool a=shader[0].step(t,0,image,sampler,out);
        bool b=shader[1].step(t,1,image,sampler,out);
        if (out.status) return out;
        if (a && b) { out.status=2; return out; }
    }
    out.status=6;
    return out;
}
}
