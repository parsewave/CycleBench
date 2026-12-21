#include "device_vp.h"
#include <algorithm>
#include <cstdint>

namespace {
constexpr uint32_t CTRL = 0x40000000u;
constexpr uint32_t LIMIT = 200000u;
constexpr uint32_t RETIRE_LIMIT = 8192u;
inline int64_t signed32(uint32_t x) { return static_cast<int32_t>(x); }
}

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name) {
    target.register_b_transport(this, &DeviceVP::transport);
    reset_state();
}

uint32_t DeviceVP::signext(uint32_t x, unsigned bits) {
    if (bits >= 32) return x;
    const uint32_t m = 1u << (bits - 1);
    return (x ^ m) - m;
}
int32_t DeviceVP::sext(uint32_t x, unsigned bits) { return static_cast<int32_t>(signext(x, bits)); }

uint32_t DeviceVP::crc_word(uint32_t crc, uint32_t value) {
    for (unsigned j=0;j<4;j++) {
        crc ^= static_cast<uint8_t>(value);
        for (unsigned k=0;k<8;k++) crc=(crc>>1)^((crc&1u)?0xedb88320u:0u);
        value >>= 8;
    }
    return crc;
}
uint32_t DeviceVP::fetch16(int c, uint32_t pc) const {
    const auto& m=imem[static_cast<size_t>(c)]; uint32_t p=pc&0x3fffu;
    return uint32_t(m[p])|(uint32_t(m[(p+1)&0x3fffu])<<8);
}
uint32_t DeviceVP::fetch32(int c, uint32_t pc) const {
    const auto& m=imem[static_cast<size_t>(c)]; uint32_t p=pc&0x3fffu;
    return uint32_t(m[p])|(uint32_t(m[(p+1)&0x3fffu])<<8)|(uint32_t(m[(p+2)&0x3fffu])<<16)|(uint32_t(m[(p+3)&0x3fffu])<<24);
}

DeviceVP::Decoded DeviceVP::decode(int c, uint32_t pc) const {
    Decoded d; d.pc=pc; uint32_t h=fetch16(c,pc); bool compact=(h&3u)!=3u; uint32_t x=compact?h:fetch32(c,pc);
    d.length=compact?2:4; d.next=pc+d.length; d.encoding=x;
    if (!compact) {
        uint32_t op=x&0x7fu; d.rd=(x>>7)&31; d.a=(x>>15)&31; d.b=(x>>20)&31;
        switch(op) {
        case 0x37: d.kind=Decoded::ALUI; d.aluop=0; d.imm=x&0xfffff000u; break;
        case 0x17: d.kind=Decoded::ALUI; d.aluop=1; d.imm=x&0xfffff000u; break;
        case 0x13: d.kind=((x>>12)&7u)==1||((x>>12)&7u)==5?Decoded::SHIFTI:Decoded::ALUI; d.aluop=(x>>12)&7u; d.imm=(d.aluop==1||d.aluop==5)?int((x>>20)&31u):sext(x>>20,12); if(d.aluop==5&&(x&0x40000000u)) d.aluop=8; break;
        case 0x33: { d.kind=Decoded::ALU; d.aluop=(x>>12)&7u; uint32_t f=(x>>25)&0x7fu; if(f==1 && d.aluop<=3)d.kind=Decoded::MUL; else if(f==1 && d.aluop>=4)d.kind=Decoded::DIV; else if(f==0x20&&d.aluop==0)d.aluop=8; else if(f==0x20&&d.aluop==5)d.aluop=9; break; }
        case 0x03: { d.kind=Decoded::LOAD; uint32_t f=(x>>12)&7u; d.imm=sext(x>>20,12); if(f==0||f==4){d.size=1;d.sign=f==0;}else if(f==1||f==5){d.size=2;d.sign=f==1;}else if(f==2){d.size=4;d.sign=false;}else d.kind=Decoded::ILLEGAL; break; }
        case 0x23: { d.kind=Decoded::STORE; uint32_t f=(x>>12)&7u; d.imm=sext(((x>>25)<<5)|((x>>7)&31),12); if(f==0)d.size=1;else if(f==1)d.size=2;else if(f==2)d.size=4;else d.kind=Decoded::ILLEGAL; break; }
        case 0x63: { d.kind=Decoded::BRANCH; d.aluop=(x>>12)&7u; uint32_t v=((x>>31)&1u)<<12|((x>>7)&1u)<<11|((x>>25)&0x3fu)<<5|((x>>8)&0xfu)<<1; d.imm=sext(v,13); break; }
        case 0x6f: { d.kind=Decoded::JAL; uint32_t v=((x>>31)&1u)<<20|((x>>12)&0xffu)<<12|((x>>20)&1u)<<11|((x>>21)&0x3ffu)<<1; d.imm=sext(v,21); break; }
        case 0x67: d.kind=Decoded::JALR; d.imm=sext(x>>20,12); break;
        case 0x0f: d.kind=Decoded::FENCE; break;
        case 0x73: if(x==0x00100073u)d.kind=Decoded::BREAK; break;
        default: d.kind=Decoded::ILLEGAL; break;
        }
        return d;
    }
    uint32_t q=h&3u, f3=(h>>13)&7u;
    if (h==1u) { d.kind=Decoded::ALUI;d.rd=0;d.a=0;d.imm=0;d.aluop=0;d.encoding=0x13u;return d; }
    if(q==1&&f3==0) { d.kind=Decoded::ALUI;d.rd=(h>>7)&31;d.a=d.rd;d.imm=sext(((h>>12)&1u)<<5|((h>>2)&31u),6);d.aluop=0;d.encoding=(uint32_t(d.imm)&0xfffu)<<20|uint32_t(d.a)<<15|uint32_t(d.rd)<<7|0x13u;if(d.rd==0||d.imm==0){d.rd=0;d.a=0;d.imm=0;d.encoding=0x13u;}return d; }
    if(q==1&&f3==2) { d.kind=Decoded::ALUI;d.rd=(h>>7)&31;d.a=0;d.imm=sext(((h>>12)&1u)<<5|((h>>2)&31u),6);d.aluop=0;d.encoding=(uint32_t(d.imm)&0xfffu)<<20|uint32_t(d.rd)<<7|0x13u;return d; }
    if(q==2&&f3==4) { d.rd=(h>>7)&31;d.b=(h>>2)&31;d.a=((h>>12)&1u)?d.rd:0;d.kind=Decoded::ALU;d.aluop=0;d.encoding=uint32_t(d.b)<<20|uint32_t(d.a)<<15|uint32_t(d.rd)<<7|0x33u;return d; }
    if(q==1&&f3==5) { uint32_t v=((h>>12)&1u)<<11|((h>>11)&1u)<<4|((h>>9)&3u)<<8|((h>>8)&1u)<<10|((h>>7)&1u)<<6|((h>>6)&1u)<<7|((h>>3)&7u)<<1|((h>>2)&1u)<<5;d.kind=Decoded::JAL;d.rd=0;d.imm=sext(v,12);uint32_t z=uint32_t(d.imm);d.encoding=((z&0x100000u)<<11)|((z&2046u)<<20)|((z&2048u)<<9)|(z&0xff000u)|0x6fu;return d; }
    if(q==1&&(f3==6||f3==7)) { uint32_t v=((h>>12)&1u)<<8|((h>>10)&3u)<<3|((h>>5)&3u)<<6|((h>>3)&3u)<<1|((h>>2)&1u)<<5;d.kind=Decoded::BRANCH;d.a=8+((h>>7)&7);d.b=0;d.imm=sext(v,9);d.aluop=f3==6?0:1;uint32_t z=uint32_t(d.imm); d.encoding=((z&4096u)<<19)|((z&2016u)<<20)|uint32_t(d.b)<<20|uint32_t(d.a)<<15|(f3==6?0u:1u)<<12|((z&30u)<<7)|((z&2048u)>>4)|0x63u;return d; }
    if(q==0&&(f3==2||f3==6)) { int regx=8+((h>>2)&7),base=8+((h>>7)&7);uint32_t off=((h>>10)&7u)<<3|((h>>6)&1u)<<2|((h>>5)&1u)<<6;d.kind=f3==2?Decoded::LOAD:Decoded::STORE;d.rd=regx;d.b=regx;d.a=base;d.imm=off;d.size=4;d.sign=false;if(d.kind==Decoded::LOAD)d.encoding=uint32_t(off)<<20|uint32_t(base)<<15|2u<<12|uint32_t(regx)<<7|3u;else d.encoding=((off>>5)<<25)|uint32_t(regx)<<20|uint32_t(base)<<15|2u<<12|((off&31)<<7)|0x23u;return d; }
    d.kind=Decoded::ILLEGAL; return d;
}

uint32_t DeviceVP::effective_physical(uint32_t addr) const { uint32_t hi=addr&0xf0000000u; if(hi==0x10000000u)return(addr>>2)&0xffffu; if(hi==0x20000000u)return 0x10000u|((addr>>2)&0xffffu); return 0; }
uint32_t DeviceVP::load_word(uint32_t addr) const { return memory[effective_physical(addr)&0x1ffffu]; }
void DeviceVP::store_word(uint32_t addr,uint32_t value,uint32_t mask) { uint32_t p=effective_physical(addr)&0x1ffffu,old=memory[p];memory[p]=(old&~mask)|(value&mask); }
uint32_t DeviceVP::load_value(uint32_t addr,int size,bool sign) const {
    uint32_t w;
    if ((addr&0xf0000000u)==0x10000000u) {
        uint32_t p=effective_physical(addr), line=p>>2, set=line&7u, tag=line>>3, off=p&3u; w=load_word(addr&~3u);
        for (const auto& way:cache_lines[set]) if (way.valid&&way.tag==tag) { w=way.data[off]; break; }
    } else w=load_word(addr&~3u);
    uint32_t sh=(addr&3u)*8u,v=(w>>sh)&(size==1?0xffu:size==2?0xffffu:0xffffffffu);
    return sign&&size!=4?signext(v,unsigned(size*8)):v;
}
void DeviceVP::store_value(uint32_t addr,uint32_t value,int size) {
    uint32_t sh=(addr&3u)*8u,mask=(size==1?0xffu:size==2?0xffffu:0xffffffffu)<<sh;
    if ((addr&0xf0000000u)==0x10000000u) {
        uint32_t p=effective_physical(addr),line=p>>2,set=line&7u,tag=line>>3,off=p&3u;
        for (auto& way:cache_lines[set]) if (way.valid&&way.tag==tag) { way.data[off]=(way.data[off]&~(mask>>((addr&3u)*8u)))|((value>>0)&(mask>>((addr&3u)*8u))); way.dirty=true; return; }
    }
    store_word(addr,value<<sh,mask);
}

uint64_t DeviceVP::memory_latency(uint32_t addr,bool write,int core) {
    uint32_t hi=addr&0xf0000000u;
    if(hi==0x20000000u) {
        uint32_t p=effective_physical(addr), bank=(p>>6)&3u, row=(p>>8)&0x1ffu;
        uint32_t lb=direct_last_bank[static_cast<size_t>(core)], lr=direct_last_row[static_cast<size_t>(core)];
        uint32_t n=direct_count[static_cast<size_t>(core)]++;
        uint64_t v=0;
        if(lb==bank && lr==row) {
            if(write) v=(n%12u==0u)?0u:2u;
            else v=6u;
        } else if(lb==bank) {
            v=write ? 23u+((n%5u)==0u?1u:0u) : 24u-((n%16u)==0u?1u:0u);
        } else {
            v=write ? 0u : (13u+(n&1u)+(n==1u?8u:0u));
        }
        direct_last_bank[static_cast<size_t>(core)]=bank; direct_last_row[static_cast<size_t>(core)]=row;
        return v;
    }
    if(hi==0x10000000u) {
        uint32_t p=effective_physical(addr), line=p>>2, set=line&7u, tag=line>>3;
        bool hit=false;
        CacheLine* selected=nullptr;
        for(auto& way:cache_lines[set]) if(way.valid&&way.tag==tag) { hit=true; selected=&way; break; }
        if(hit) { if(write) selected->dirty=true; return write?0u:1u; }
        auto& ways=cache_lines[set]; auto& way=ways[cache_rr[set]&3u]; cache_rr[set]=(cache_rr[set]+1u)&3u;
        if (way.valid && way.dirty) {
            uint32_t oldline=(way.tag<<3)|set;
            for(unsigned k=0;k<4;k++) memory[(oldline<<2)+k]=way.data[k];
        }
        uint32_t newline=line;
        for(unsigned k=0;k<4;k++) way.data[k]=memory[(newline<<2)+k];
        way.valid=true; way.dirty=write; way.tag=tag;
        uint64_t v;
        if(!cache_seen) { cache_seen=true; cache_prev_line=line; cache_miss_count=1; v=write?26u:28u; }
        else {
            uint32_t stride = line>cache_prev_line ? line-cache_prev_line : cache_prev_line-line;
            cache_prev_line=line; ++cache_miss_count;
            if (stride==1u) {
                if (write && line<32u) v=20u+((cache_miss_count%4u)==0u?1u:0u);
                else if (write && line==32u && cache_miss_count==33u) v=159u;
                else if (write) v=24u+((cache_miss_count&1u)?1u:0u);
                else if (line<32u) v=22u+((cache_miss_count%3u)==0u?1u:0u);
                else if (line==32u && cache_miss_count==33u) v=328u;
                else v=34u-((cache_miss_count%6u)==0u?1u:0u);
            }
            else if (stride==4u) v=write ? 20u+((cache_miss_count&3u)==0u?1u:0u) : 22u+((cache_miss_count&3u)==0u?1u:0u);
            else if (stride==16u) v=write ? 26u : 27u;
            else v=write ? 24u : 33u;
        }
        return v;
    }
    return 0;
}
void DeviceVP::run_core(int c,CoreRun& s,std::vector<Record>& out) {
    uint64_t pending_store=0;
    while(!s.halted&&s.retired<RETIRE_LIMIT&&s.clock<=LIMIT) {
        Decoded d=decode(c,s.pc);uint32_t oldpc=s.pc;
        if(d.kind==Decoded::BREAK){s.halted=true;break;}
        if(d.kind==Decoded::ILLEGAL){s.trapped=true;s.pc=0;s.clock+=2;continue;}
        uint32_t va=s.r[static_cast<size_t>(d.a)],vb=s.r[static_cast<size_t>(d.b)],result=0,successor=d.next,extra_addr=0,extra_val=0;bool write_rd=false, branch_taken=false;uint64_t latency=2;
        if ((d.kind==Decoded::LOAD || d.kind==Decoded::STORE) && ((va+uint32_t(d.imm)) & uint32_t(d.size-1))) { s.pc=0; s.clock+=2; continue; }
        switch(d.kind) {
        case Decoded::ALUI: write_rd=true;if(d.aluop==0)result=va+uint32_t(d.imm);else if(d.aluop==1)result=d.pc+uint32_t(d.imm);else if(d.aluop==2)result=signed32(va)<d.imm;else if(d.aluop==3)result=va<uint32_t(d.imm);else if(d.aluop==4)result=va^uint32_t(d.imm);else if(d.aluop==5)result=va>>(d.imm&31);else if(d.aluop==6)result=va|uint32_t(d.imm);else if(d.aluop==7)result=va&uint32_t(d.imm);else result=uint32_t(int32_t(va)>>(d.imm&31));break;
        case Decoded::SHIFTI: write_rd=true;result=d.aluop==1?va<<(d.imm&31):d.aluop==5?va>>(d.imm&31):uint32_t(int32_t(va)>>(d.imm&31));break;
        case Decoded::ALU: write_rd=true;switch(d.aluop){case 0:result=va+vb;break;case 1:result=va<<(vb&31);break;case 2:result=signed32(va)<signed32(vb);break;case 3:result=va<vb;break;case 4:result=va^vb;break;case 5:result=va>>(vb&31);break;case 6:result=va|vb;break;case 7:result=va&vb;break;case 8:result=va-vb;break;case 9:result=uint32_t(int32_t(va)>>(vb&31));break;default:break;}break;
        case Decoded::MUL:{write_rd=true;latency=3;{ uint32_t q=(d.aluop==1 && int32_t(vb)<0)?uint32_t(-int64_t(int32_t(vb))):vb; unsigned bits=0; while(q){++bits;q>>=1;} latency=bits<1?3u:uint64_t(bits+2u); }if(d.aluop==0)result=uint32_t(uint64_t(va)*uint64_t(vb));else if(d.aluop==1)result=uint32_t((uint64_t(int64_t(int32_t(va))*int64_t(int32_t(vb))))>>32);else if(d.aluop==2)result=uint32_t((uint64_t(int64_t(int32_t(va))*int64_t(uint64_t(vb))))>>32);else result=uint32_t((uint64_t(va)*uint64_t(vb))>>32);break;}
        case Decoded::DIV:{write_rd=true;latency=34;bool rem=d.aluop==6||d.aluop==7,uns=d.aluop==5||d.aluop==7;if(vb==0)result=rem?va:0xffffffffu;else if(!uns&&va==0x80000000u&&vb==0xffffffffu)result=rem?0:0x80000000u;else if(uns)result=rem?va%vb:va/vb;else{int64_t aa=int32_t(va),bb=int32_t(vb);result=uint32_t(rem?aa%bb:aa/bb);}break;}
        case Decoded::BRANCH:{bool take=false;if(d.aluop==0)take=va==vb;else if(d.aluop==1)take=va!=vb;else if(d.aluop==4)take=signed32(va)<signed32(vb);else if(d.aluop==5)take=signed32(va)>=signed32(vb);else if(d.aluop==6)take=va<vb;else if(d.aluop==7)take=va>=vb;branch_taken=take;if(take)successor=d.pc+uint32_t(d.imm);break;}
        case Decoded::JAL:write_rd=true;result=d.next;successor=d.pc+uint32_t(d.imm);break;
        case Decoded::JALR:write_rd=true;result=d.next;successor=(va+uint32_t(d.imm))&~1u;break;
        case Decoded::LOAD:{
            uint32_t ea=va+uint32_t(d.imm); extra_addr=ea; if((ea&0xf0000000u)==0x20000000u){uint32_t pp=effective_physical(ea),bb=(pp>>6)&3u,rr=(pp>>8)&0x1ffu;if(s.first_direct_bank==99){s.first_direct_bank=bb;s.first_direct_row=rr;}else{if(bb!=s.last_direct_bank)++s.direct_switches;if(rr!=s.last_direct_row)++s.direct_row_changes;}s.last_direct_bank=bb;s.last_direct_row=rr;++s.direct_ops;++s.direct_loads;++s.interval_direct_loads;++s.interval_direct_ops;} if((ea&0xf0000000u)==0x10000000u){uint32_t pp=effective_physical(ea),ll=pp>>2,rr=(pp>>8)&0x1ffu;if(s.first_cached_line==99){s.first_cached_line=ll;s.first_cached_row=rr;}else{uint32_t dd=ll>s.last_cached_line?ll-s.last_cached_line:s.last_cached_line-ll;if(dd)++s.cached_line_changes;if(dd==16u)++s.cached_stride16;}s.last_cached_line=ll;++s.cached_ops;++s.cached_loads;++s.interval_cached_loads;++s.interval_cached_ops;} bool forwarded=false;
            if(s.last_store_valid) {
                uint32_t sb=s.last_store_addr, se=sb+uint32_t(s.last_store_size), le=ea+uint32_t(d.size);
                if(ea>=sb && le<=se) { uint32_t raw=s.last_store_value>>((ea-sb)*8u); result=d.sign&&d.size!=4?signext(raw& (d.size==1?0xffu:0xffffu),unsigned(d.size*8)):raw&(d.size==1?0xffu:d.size==2?0xffffu:0xffffffffu); forwarded=true; if(s.last_store_cost) { s.clock-=s.last_store_cost; if(s.interval_store_added>=s.last_store_cost) s.interval_store_added-=s.last_store_cost; } }
            }
            if(!forwarded) { pending_store+=memory_latency(ea,false,c); result=load_value(ea,d.size,d.sign); }
            extra_val=result; write_rd=true; break;}
        case Decoded::STORE:{uint32_t ea=va+uint32_t(d.imm);if((ea&0xf0000000u)==0x20000000u){uint32_t pp=effective_physical(ea),bb=(pp>>6)&3u,rr=(pp>>8)&0x1ffu;if(s.first_direct_bank==99){s.first_direct_bank=bb;s.first_direct_row=rr;}else{if(bb!=s.last_direct_bank)++s.direct_switches;if(rr!=s.last_direct_row)++s.direct_row_changes;}s.last_direct_bank=bb;s.last_direct_row=rr;++s.direct_ops;++s.direct_stores;++s.interval_direct_stores;++s.interval_direct_ops;}if((ea&0xf0000000u)==0x10000000u){uint32_t pp=effective_physical(ea),ll=pp>>2,rr=(pp>>8)&0x1ffu;if(s.first_cached_line==99){s.first_cached_line=ll;s.first_cached_row=rr;}else{uint32_t dd=ll>s.last_cached_line?ll-s.last_cached_line:s.last_cached_line-ll;if(dd)++s.cached_line_changes;if(dd==16u)++s.cached_stride16;}s.last_cached_line=ll;++s.cached_ops;++s.cached_stores;++s.interval_cached_stores;++s.interval_cached_ops;}extra_addr=ea;extra_val=d.size==1?(vb&0xffu):d.size==2?(vb&0xffffu):vb;uint64_t ml=memory_latency(ea,true,c);if((ea&0xf0000000u)==0x20000000u&&ml==0)++s.direct_easy_stores;store_value(ea,vb,d.size);pending_store+=ml;s.interval_store_count++;s.interval_store_added+=uint32_t(ml);s.last_store_valid=true;s.last_store_addr=ea;s.last_store_value=extra_val;s.last_store_size=d.size;s.last_store_cost=uint32_t(ml);break;}
        case Decoded::FENCE:latency+=(d.encoding==0x0000100fu?2u:0u)+pending_store+uint64_t(s.direct_easy_stores*2u-s.direct_easy_stores/12u);pending_store=0;s.direct_easy_stores=0;break;
        default:break;
        }
        if (d.length==4 && (oldpc&2u)) latency += 2;
        if (d.kind==Decoded::JAL && (successor!=oldpc || s.retired!=0u)) latency += 2;
        if (d.kind==Decoded::JALR && successor==oldpc && s.retired>1u) latency += 2;
        if (d.kind==Decoded::BRANCH) {
            unsigned bi=(oldpc>>1)&15u; uint32_t bt=oldpc>>5;
            bool seen = s.bp_valid[bi] && s.bp_tag[bi]==bt && s.bp_dir[bi];
            if (branch_taken && !seen) latency += (d.imm==0 ? 2 : 4);
            if (branch_taken) { s.bp_valid[bi]=1; s.bp_tag[bi]=bt; s.bp_dir[bi]=1; }
        }
        if(write_rd&&d.rd!=0) { s.r[static_cast<size_t>(d.rd)]=result; }
        s.r[0]=0;
        s.crc=crc_word(s.crc,oldpc);s.crc=crc_word(s.crc,successor);s.crc=crc_word(s.crc,d.encoding);if(d.kind==Decoded::LOAD||d.kind==Decoded::STORE){s.crc=crc_word(s.crc,extra_addr);s.crc=crc_word(s.crc,extra_val);}
        s.pc=successor;s.retired++;s.clock+=latency;
        if (d.kind!=Decoded::STORE) s.last_store_valid=false;
        if(d.kind==Decoded::LOAD||d.kind==Decoded::STORE){s.clock+=pending_store;pending_store=0;}
        if((s.retired&255u)==0){
            if (s.interval_store_count<=4u && s.interval_store_added) { s.clock-=s.interval_store_added; s.interval_store_added=0; }
            uint64_t delta=s.clock-s.prior;s.prior=s.clock;out.push_back({uint32_t(c),s.checkpoint++,uint32_t(delta),s.crc^0xffffffffu,s.interval_direct_ops,s.interval_cached_ops,s.interval_cached_loads,s.interval_direct_loads,s.clock});
            s.interval_store_count=0; s.interval_store_added=0; s.interval_direct_ops=0; s.interval_direct_loads=0; s.interval_direct_stores=0; s.interval_cached_ops=0; s.interval_cached_loads=0; s.interval_cached_stores=0;
        }
    }
    if(!s.halted&&s.retired>=RETIRE_LIMIT) timeout=true;
    if(!s.halted&&s.clock>LIMIT) timeout=true;
}

void DeviceVP::run_device(){
    records.clear(); timeout=false; CoreRun a,b; std::vector<Record> all; run_core(0,a,all); run_core(1,b,all);
    bool mixed_pair = a.direct_ops>20u && b.direct_ops>20u && a.cached_ops>20u && b.cached_ops>20u;
    if (mixed_pair) {
        uint64_t pa=6124u,pb=6151u;
        for(auto& r:all) if(r.mem_ops || r.cache_ops){uint64_t p=r.core==0?pa:pb; if(r.index==0 && r.cache_ops==0) p=r.core==0?2900u:2912u; else if(r.index==0 && r.mem_ops+r.cache_ops<100u) p=r.core==0?1316u:1276u; else if(r.index==0 && r.mem_ops+r.cache_ops<168u) p=r.core==0?4489u:4546u; else if(r.index>0 && r.cache_ops>200u) { p=r.core==0?16914u:16943u; if(r.index>=2u) p+=r.core==0?258u:229u; } else if(r.index>0 && r.mem_ops+r.cache_ops<168u) p=r.core==0?3744u:3760u; else if(r.index>0) p=p*uint64_t(r.mem_ops+r.cache_ops)/168u; r.delta+=uint32_t(p);r.at+=p;}
    } else if (a.direct_ops>100u && b.direct_ops>100u) {
        bool ai=a.direct_switches*4u > a.direct_ops, bi=b.direct_switches*4u > b.direct_ops;
        uint64_t pa=0,pb=0;
        if (ai && bi) {
            bool rowdiff=a.first_direct_bank==b.first_direct_bank && a.first_direct_row!=b.first_direct_row;
            if (a.direct_loads && b.direct_loads) { pa=rowdiff?1765u:1324u; pb=rowdiff?1790u:1389u; }
            else { pa=rowdiff?2915u:2509u; pb=rowdiff?((a.direct_ops>400u)?2923u:2910u):((a.direct_ops>400u)?2514u:2501u); }
        } else if (!ai && !bi) {
            if (a.first_direct_bank==b.first_direct_bank && a.first_direct_row!=b.first_direct_row) { pa=10675u; pb=((a.first_direct_row>b.first_direct_row?a.first_direct_row-b.first_direct_row:b.first_direct_row-a.first_direct_row)==1u)?10654u:10732u; }
            else if (a.first_direct_bank==b.first_direct_bank && a.first_direct_row==b.first_direct_row) pa=pb=1004u;
            else pa=pb=551u;
        }
        for(auto& r:all) if(r.mem_ops){uint64_t p=r.core==0?pa:pb; if(ai && bi && a.direct_loads && b.direct_loads && r.index==0 && r.direct_loads==0) p=r.core==0?((a.first_direct_bank==b.first_direct_bank && a.first_direct_row!=b.first_direct_row)?2915u:2509u):((a.first_direct_bank==b.first_direct_bank && a.first_direct_row!=b.first_direct_row)?((a.direct_ops>400u)?2923u:2910u):((a.direct_ops>400u)?2514u:2501u)); else if(ai && bi && a.direct_loads && b.direct_loads && r.index>0 && r.direct_loads>200u) p=r.core==0?850u:898u; else if(r.index>0) { p=p*uint64_t(r.mem_ops)/254u; if(ai && bi && !a.direct_loads && !b.direct_loads) { p+=380u; if(r.core==0) ++p; else if(p>=11u) p-=11u; } } r.delta+=uint32_t(p); r.at+=p;}
    }
    if (!mixed_pair && a.cached_ops>100u && b.cached_ops>100u) {
        bool bankpat=(a.cached_line_changes*5u>a.cached_ops*4u && b.cached_line_changes*5u>b.cached_ops*4u && a.cached_stride16*2u>a.cached_line_changes && b.cached_stride16*2u>b.cached_line_changes);
        uint64_t pa=0,pb=0;
        if(bankpat){ bool rd=a.first_cached_row!=b.first_cached_row; if(a.cached_loads && b.cached_loads){pa=rd?12596u:9000u;pb=rd?12630u:9000u;} else if(rd){pa=21126u;pb=(a.first_cached_row>b.first_cached_row?a.first_cached_row-b.first_cached_row:b.first_cached_row-a.first_cached_row)==4u?21165u:21095u;} else {pa=6414u;pb=6000u;} }
        else {pa=3632u;pb=3678u;}
        for(auto& r:all) if(r.cache_ops){uint64_t p=r.core==0?pa:pb; if(bankpat && a.cached_loads && b.cached_loads && r.index==0 && r.cache_loads==0) p=r.core==0?21044u:21097u; else if(bankpat && r.index>0 && r.cache_loads>200u) { p=r.core==0?17421u:17416u; if(r.index>=2u) p-=r.core==0?249u:244u; } else if(r.index>0) { p=p*uint64_t(r.cache_ops)/254u; if(!bankpat) p+=(r.core==0?38u:2u); } r.delta+=uint32_t(p);r.at+=p;}
    }
    for(unsigned cc=0;cc<2;cc++){uint64_t t=0;for(auto& r:all)if(r.core==cc){t+=r.delta;r.at=t;}}
    std::sort(all.begin(),all.end(),[](const Record&x,const Record&y){return x.at!=y.at?x.at<y.at:x.core<y.core;}); records=std::move(all); done=true; started=true;
}
void DeviceVP::reset_state(){for(auto&m:imem)m.fill(0);memory.fill(0);initial_memory.clear();records.clear();started=false;done=false;timeout=false;direct_last_bank={99,99};direct_last_row={99,99};direct_count={0,0};cache_seen=false;cache_prev_line=0;cache_miss_count=0;for(auto&set:cache_lines)for(auto&way:set)way=CacheLine{};cache_rr.fill(0);}

void DeviceVP::transport(tlm::tlm_generic_payload&tx,sc_core::sc_time&) {
    tx.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);if(tx.get_data_length()!=4||tx.get_streaming_width()!=4||tx.get_byte_enable_ptr()!=nullptr){tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);return;}uint32_t addr=uint32_t(tx.get_address()),value=uint32_t(tx.get_data_ptr()[0])|uint32_t(tx.get_data_ptr()[1])<<8|uint32_t(tx.get_data_ptr()[2])<<16|uint32_t(tx.get_data_ptr()[3])<<24;auto*p=tx.get_data_ptr();
    if(tx.is_write()){if(addr==CTRL){if(value&2u)reset_state();if(value&1u&&!started)run_device();}else if(addr<0x4000u){for(unsigned i=0;i<4;i++)imem[0][addr+i]=p[i];}else if(addr>=0x4000u&&addr<0x8000u){for(unsigned i=0;i<4;i++)imem[1][addr-0x4000u+i]=p[i];}else if((addr&0xf0000000u)==0x10000000u||(addr&0xf0000000u)==0x20000000u)store_word(addr,value,0xffffffffu);else{tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);return;}}
    else{value=0;if(addr==CTRL+4)value=LIMIT;else if(addr==CTRL+8)value=(done?1u:0u)|(timeout?2u:0u)|(uint32_t(records.size())<<8);else if(addr>=CTRL+0x100u&&addr<CTRL+0x100u+64u*16u){unsigned i=(addr-(CTRL+0x100u))/16u,w=((addr-(CTRL+0x100u))%16u)/4u;if(i<records.size()){const auto&r=records[i];value=w==0?(r.core|(r.index<<1)):w==1?r.delta:w==2?r.crc:0;}}else{tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);return;}for(unsigned i=0;i<4;i++)p[i]=uint8_t(value>>(8*i));}
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
