#pragma once
#include "bus.h"

namespace vp {
inline U sx(U x, int n) { return I(x << (32-n)) >> (32-n); }

// A jump may enter the second half of a wide instruction. Decode from
// the actual bytes, including compact encodings beyond the assembler's
// mnemonic subset. Hints contribute the canonical NOP to the trace.
inline U expand(U h){
    U q=h&3, f=h>>13, d=h>>7&31, b=h>>2&31, a=8+(d&7), r=8+(b&7);
    U imm=sx((h>>12&1)*32+b,6);
    auto immop=[](U rd,U rs,U val,U fn=0,U opcode=19){
        return val<<20 | rs<<15 | fn<<12 | rd<<7 | opcode;
    };
    auto store=[](U base,U src,U off){
        return (off>>5)<<25 | src<<20 | base<<15 | 2<<12 | (off&31)<<7 | 35;
    };
    if(!q){
        U off=(h>>7&56)|(h>>4&4)|(h<<1&64);
        if(f==2) return immop(r,a,off,2,3);
        if(f==6) return store(a,r,off);
        U n=(h>>1&960)|(h>>7&48)|(h>>2&8)|(h>>4&4);
        if(!f && n) return immop(r,2,n);
    }
    if(q==1){
        if(!f || f==2) return !d || (!f&&!imm) ? 19 : immop(d,f?0:d,imm);
        if(f==1 || f==5){
            U j=sx((h>>1&2048)|(h<<2&1024)|(h>>1&768)|(h<<1&128)|
                   (h>>1&64)|(h<<3&32)|(h>>7&16)|(h>>2&14),12);
            return (j>>20&1)<<31 | (j&2046)<<20 | (j&2048)<<9 | (j&0xff000) |
                (f==1?128:0) | 111;
        }
        if(f>=6){
            U k=sx((h>>4&256)|(h<<1&192)|(h<<3&32)|(h>>7&24)|(h>>2&6),9);
            return (k>>12&1)<<31 | (k&2016)<<20 | a<<15 | (f-6)<<12 |
                (k&30)<<7 | (k>>11&1)<<7 | 99;
        }
        if(f==3 && imm){
            if(d==2) return immop(2,2,sx((h>>3&512)|(h<<4&384)|(h<<1&64)|(h<<3&32)|(h>>2&16),10));
            return d ? imm<<12 | d<<7 | 55 : 19;
        }
        if(f==4){
            U t=h>>10&3;
            if(t==2) return immop(a,a,imm,7);
            if(h&4096) return 0;
            if(t<2) return b?immop(a,a,b+(t<<10),5):19;
            U fn = (h >> 5) & 3;
            U op = !fn ? 0x40000000 : fn == 1 ? 0x4000 : fn == 2 ? 0x6000 : 0x7000;
            return op|r<<20|a<<15|a<<7|51;
        }
    }
    if(q==2){
        if(!f && !(h&4096)) return d&&b ? immop(d,d,b,1):19;
        if(f==2 && d) return immop(d,2,(h>>7&32)|(h>>2&28)|(h<<4&192),2,3);
        if(f==6) return store(2,b,(h>>7&60)|(h>>1&192));
        if(f==4){
            U add=h>>12&1;
            if(!b) return d ? immop(add,d,0,0,103) : add?0x100073:0;
            return d ? b<<20 | (add?d:0)<<15 | d<<7 | 51 : 19;
        }
    }
    return 0;
}

struct Instruction { U pc=0,word=0,seq=0,pred=0; };
struct Work {
    U csr = 0, update = 0;
    bool returning = false;
    Instruction ins;
    U next=0,target=0,value=0,addr=0,dest=0,cause=0,extra=0,be=0,wdata=0;
    bool branch=false,taken=false,load=false,store=false,fence=false,sync=false;
    U extract(U data) const {
        U shifted=data>>(8*(addr&3));
        switch(ins.word>>12&7){
            case 0:return sx(shifted,8);
            case 1:return sx(shifted,16);
            case 4:return shifted&255;
            case 5:return shifted&65535;
            default:return shifted;
        }
    }
};

// Trap state can matter when a control transfer enters a different
// halfword stream. No external interrupt sources are connected.
struct Machine {
    U status = 0, vector = 0, epc = 0, cause = 0, enables = 0;
    std::uint64_t clocks = 0, retired = 0;

    void decode(Work& w, U a, U f) const {
        U v = w.ins.word, id = v >> 20, src = (v >> 15) & 31;
        if (v == 0x30200073) {
            w.sync = w.returning = true;
            w.next = epc;
            return;
        }
        if (!(f & 3)) {
            w.cause = v == 0x100073 ? 3 : v == 115 ? 11 : 2;
            return;
        }
        switch (id) {
        case 0x300: w.value = 0x1800 | status; break;
        case 0x304: w.value = enables; break;
        case 0x305: w.value = vector; break;
        case 0x341: w.value = epc; break;
        case 0x342: w.value = cause; break;
        case 0xb00: w.value = U(clocks); break;
        case 0xb80: w.value = clocks >> 32; break;
        case 0xb02: w.value = U(retired); break;
        case 0xb82: w.value = retired >> 32; break;
        case 0x301: case 0x343: case 0x344:
        case 0xf11: case 0xf12: case 0xf13: case 0xf14: break;
        default: w.cause = 2; return;
        }
        if ((f & 3) == 1 || src) {
            if (id >= 0xc00 || id == 0x344) { w.cause = 2; return; }
            U operand = (f & 4) ? src : a;
            w.csr = id;
            w.update = (f & 3) == 2 ? w.value | operand :
                       (f & 3) == 3 ? w.value & ~operand : operand;
        }
    }

    void advance(const Work* w) {
        U id = w ? w->csr : 0;
        auto count = [=](std::uint64_t& n, U lo, bool inc) {
            if (id == lo) n = (n & 0xffffffff00000000ULL) | w->update;
            else if (id == lo + 128) n = (std::uint64_t(w->update) << 32) | U(n);
            else if (inc) ++n;
        };
        count(clocks, 0xb00, true);
        count(retired, 0xb02, w && !w->cause);
        if (!w) return;
        if (w->cause) {
            epc = w->ins.pc;
            cause = w->cause;
            status = (status & 8) << 4;
        } else if (w->returning) status = 128 | (status >> 4);
        else switch (id) {
        case 0x300: status = w->update & 0x88; break;
        case 0x304: enables = w->update; break;
        case 0x305: vector = w->update & ~3u; break;
        case 0x341: epc = w->update & ~1u; break;
        case 0x342: cause = w->update; break;
        }
    }
};

// Only MULH treats the multiplier as signed. A zero multiplier still
// occupies the first step. Division examines the entire quotient.
inline U iterations(U f, U b, const Timing& t) {
    if (f >= 4) return t.DivSteps;
    U magnitude = f == 1 && I(b) < 0 ? -b : b;
    int bits = 0;
    for (; magnitude; magnitude >>= 1) ++bits;
    return std::max(t.MulMin, bits);
}

inline Work execute(Instruction ins, const U *x, const Machine& machine, const Timing& t) {
    Work w{};
    w.ins=ins;
    w.next=ins.seq;
    const U v=ins.word, op=v&127, f=v>>12&7, top=v>>25;
    U a=x[v>>15&31], b=x[v>>20&31], i=sx(v>>20,12), j=v>>7&31;
    w.dest=j;
    switch(op){
    case 0x37: w.value=v&~4095u; break;
    case 0x17: w.value=ins.pc+(v&~4095u); break;
    case 0x6f:
        w.value=ins.seq;
        w.next=ins.pc+sx((v>>11&0x100000)|(v&0xff000)|(v>>9&2048)|(v>>20&2046),21);
        break;
    case 0x67:
        if(f) w.cause=2;
        w.value=ins.seq;
        w.next=(a+i)&~1u;
        break;
    case 0x63:
        w.dest=0;
        w.branch=true;
        w.target=ins.pc+sx((v>>19&4096)|(v<<4&2048)|(v>>20&2016)|(v>>7&30),13);
        if(f==2 || f==3) w.cause=2;
        w.taken=(f<2?a==b:f<6?I(a)<I(b):a<b) ^ bool(f&1);
        if(w.taken) w.next=w.target;
        break;
    case 3: case 35: {
        w.store=op==35; w.load=!w.store;
        if(f==3 || f>5 || (w.store&&f>=4)) {w.cause=2;break;}
        w.addr=a+(w.store?sx((top<<5)|j,12):i);
        U size=1u<<(f&3);
        if(w.addr&(size-1)) w.cause=w.store ? 6:4;
        if(w.store) {
            w.dest=0;
            w.value=b&(~0u>>(32-8*size));
            w.be=((1u<<size)-1)<<(w.addr&3);
            w.wdata=size==1?w.value*0x01010101u:size==2?w.value*65537:w.value;
        }
        break;
    }
    case 15: w.fence=true; w.sync=f==1; w.dest=0; if(f>1)w.cause=2; break;
    case 0x73: machine.decode(w, a, f); break;
    case 19: case 51:
        if(op==51 && top==1){
            int64_t l=I(a), r=I(b);
            w.extra = iterations(f, b, t);
            switch(f){
                case 0: w.value=a*b;break;
                case 1: w.value=uint64_t(l*r)>>32;break;
                case 2: w.value=uint64_t(l*b)>>32;break;
                case 3: w.value=uint64_t(a)*b>>32;break;
                case 4: w.value=b?U(l/r):~0u;break;
                case 5: w.value=b?a/b:~0u;break;
                case 6: w.value=b?U(l%r):a;break;
                case 7: w.value=b?a%b:a;break;
            }
        } else {
            if(op==19) {
                b=i;
                if((f==1&&top)||(f==5&&top&&top!=32)) w.cause=2;
            } else if(top && !(top==32&&(f==0||f==5))) w.cause=2;
            switch(f){
                case 0: w.value=op==51&&top?a-b:a+b;break;
                case 1: w.value=a<<(b&31);break;
                case 2: w.value=I(a)<I(b);break;
                case 3: w.value=a<b;break;
                case 4: w.value=a^b;break;
                case 5: w.value=top?U(I(a)>>(b&31)):a>>(b&31);break;
                case 6: w.value=a|b;break;
                case 7: w.value=a&b;break;
            }
        }
        break;
    default:w.cause=2;
    }
    if(w.cause) {w.next=machine.vector;w.dest=0;w.load=w.store=w.branch=w.fence=false;}
    return w;
}
}
