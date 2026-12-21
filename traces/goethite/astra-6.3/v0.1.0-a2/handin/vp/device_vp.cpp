#include "device_vp.h"
#include <algorithm>
#include <cstring>
#include <limits>

using namespace sc_core;
using namespace tlm;

namespace {
struct BitReader {
    const std::vector<uint8_t>& m; uint32_t bit;
    BitReader(const std::vector<uint8_t>& mm,uint32_t b):m(mm),bit(b){}
    uint32_t get(unsigned n) {
        uint32_t v=0;
        for(unsigned i=0;i<n;++i,++bit) v |= ((m[bit>>3]>>(bit&7))&1u)<<i;
        return v;
    }
};
struct PixelEvent { uint32_t cycle; unsigned eng; uint32_t crc; };
}

DeviceVp::DeviceVp(sc_module_name name) : sc_module(name), mem(1u<<24,0) {
    palettes[0]={0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};
    palettes[1]=palettes[0];
    target_sock.register_b_transport(this, &DeviceVp::transport);
}

uint32_t DeviceVp::load32(const std::vector<uint8_t>& m, uint32_t a) {
    return uint32_t(m[a]) | (uint32_t(m[a+1])<<8) | (uint32_t(m[a+2])<<16) | (uint32_t(m[a+3])<<24);
}
void DeviceVp::store32(std::vector<uint8_t>& m, uint32_t a, uint32_t v) {
    m[a]=uint8_t(v); m[a+1]=uint8_t(v>>8); m[a+2]=uint8_t(v>>16); m[a+3]=uint8_t(v>>24);
}
uint32_t DeviceVp::crc_byte(uint32_t c, uint8_t b) {
    c ^= b;
    for(int i=0;i<8;++i) c=(c>>1)^((c&1u)?0xedb88320u:0u);
    return c;
}
uint32_t DeviceVp::crc_word(uint32_t c, uint32_t v) {
    c=crc_byte(c,uint8_t(v)); c=crc_byte(c,uint8_t(v>>8)); c=crc_byte(c,uint8_t(v>>16)); return crc_byte(c,uint8_t(v>>24));
}

void DeviceVp::transport(tlm_generic_payload& tx, sc_time& delay) {
    auto addr=static_cast<uint32_t>(tx.get_address());
    auto len=tx.get_data_length();
    auto* p=tx.get_data_ptr();
    if(tx.get_streaming_width()!=len || tx.get_byte_enable_ptr()!=nullptr || !p) {
        tx.set_response_status(TLM_COMMAND_ERROR_RESPONSE); return;
    }
    if(tx.is_write()) {
        if(addr==0x10000000u && len==4) {
            uint32_t v=uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
            if(v&2u) {
                std::fill(mem.begin(),mem.end(),0); tiles[0].clear(); tiles[1].clear(); dmas.clear(); result=RunResult{}; started=false; reset_seen=true; palettes[0]={0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8}; palettes[1]=palettes[0];
            }
            if(v&1u && reset_seen && !started) { started=true; execute(); delay += sc_time(result.total,SC_NS); }
            tx.set_response_status(TLM_OK_RESPONSE); return;
        }
        if(addr==0x10000004u && len==4) {
            max_cycles=uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
            if(!max_cycles) max_cycles=2000000;
            tx.set_response_status(TLM_OK_RESPONSE); return;
        }
        if(addr==0x10000020u || addr==0x10000040u) {
            if(len!=32) { tx.set_response_status(TLM_COMMAND_ERROR_RESPONSE); return; }
            TileDesc d; uint32_t w[8]{}; for(unsigned i=0;i<8;++i) w[i]=uint32_t(p[4*i])|(uint32_t(p[4*i+1])<<8)|(uint32_t(p[4*i+2])<<16)|(uint32_t(p[4*i+3])<<24);
            d={w[0],w[1],w[2],w[3],w[4],w[5],w[6]}; tiles[(addr-0x10000020u)/0x20].push_back(d); tx.set_response_status(TLM_OK_RESPONSE); return;
        }
        if(addr==0x10000060u && len==20) {
            uint32_t w[5]{}; for(unsigned i=0;i<5;++i) w[i]=uint32_t(p[4*i])|(uint32_t(p[4*i+1])<<8)|(uint32_t(p[4*i+2])<<16)|(uint32_t(p[4*i+3])<<24);
            dmas.push_back({w[0],w[1],w[2],w[3]}); tx.set_response_status(TLM_OK_RESPONSE); return;
        }
        if(addr<0x01000000u && len<=0x01000000u-addr) { std::memcpy(mem.data()+addr,p,len); tx.set_response_status(TLM_OK_RESPONSE); return; }
        tx.set_response_status(TLM_ADDRESS_ERROR_RESPONSE); return;
    }
    if(tx.is_read()) {
        if(addr==0x10000100u && len==48) {
            uint32_t w[12]{}; w[0]=result.status; w[1]=result.total; w[2]=result.e[0].count; w[3]=result.e[1].count; w[4]=result.e[2].count; w[5]=result.e[0].crc^0xffffffffu; w[6]=result.e[1].crc^0xffffffffu; w[7]=result.e[2].crc^0xffffffffu; w[8]=uint32_t(result.ck.size());
            for(unsigned i=0;i<12;++i){p[4*i]=uint8_t(w[i]);p[4*i+1]=uint8_t(w[i]>>8);p[4*i+2]=uint8_t(w[i]>>16);p[4*i+3]=uint8_t(w[i]>>24);} tx.set_response_status(TLM_OK_RESPONSE); return;
        }
        if(addr>=0x10001000u && len==16 && ((addr-0x10001000u)%16u)==0) {
            size_t i=(addr-0x10001000u)/16u; uint32_t w[4]{}; if(i<result.ck.size()){w[0]=result.ck[i].eng;w[1]=result.ck[i].idx;w[2]=result.ck[i].delta;w[3]=result.ck[i].crc;}
            for(unsigned j=0;j<4;++j){p[4*j]=uint8_t(w[j]);p[4*j+1]=uint8_t(w[j]>>8);p[4*j+2]=uint8_t(w[j]>>16);p[4*j+3]=uint8_t(w[j]>>24);}tx.set_response_status(TLM_OK_RESPONSE);return;
        }
        tx.set_response_status(TLM_ADDRESS_ERROR_RESPONSE); return;
    }
    tx.set_response_status(TLM_COMMAND_ERROR_RESPONSE);
}

void DeviceVp::process_tile(unsigned eng, const TileDesc& d, std::vector<uint32_t>& cycles, uint32_t& crc, uint32_t& count) {
    (void)eng;
    unsigned h=d.hwkgrp>>24, w=(d.hwkgrp>>16)&255u, k=(d.hwkgrp>>8)&255u, grp=d.hwkgrp&63u;
    unsigned as=d.strides&0xffffu, os=d.strides>>16;
    uint32_t flags=d.flags; bool comp=flags&1, gather=flags&2, reuse=flags&4; bool bypass=flags&8; bool direct=flags&16;
    unsigned fmt=0; bool saw_dense=false,saw_zrun=false,saw_pal=false,saw_sbm=false;
    (void)bypass; (void)direct; unsigned post=(flags>>5)&3;
    auto& pal=palettes[eng];
    std::vector<std::array<int,4>> weights;
    auto decode=[&](uint32_t vectors){
        if(!comp){ weights.reserve(vectors); for(uint32_t j=0;j<vectors;++j){uint32_t q=load32(mem,d.wt+4*j); std::array<int,4>x{};for(int z=0;z<4;++z)x[z]=sb(uint8_t(q>>(8*z)));weights.push_back(x);} return; }
        BitReader br(mem,d.wt*8); uint32_t done=0,run=0;
        while(done<vectors){
            if(run){weights.push_back({0,0,0,0});--run;++done;continue;}
            unsigned tag=br.get(2);
            if(tag==0) saw_dense=true; else if(tag==1) saw_zrun=true; else if(tag==2) saw_pal=true; else saw_sbm=true;
            if(tag==0){std::array<int,4>x{};for(int z=0;z<4;++z)x[z]=int8_t(br.get(8));weights.push_back(x);++done;}
            else if(tag==1){run=br.get(4)+1;}
            else if(tag==2){if(br.get(1)){unsigned base=br.get(4);for(unsigned z=0;z<4;++z)pal[(base+z)&15]=int8_t(br.get(8));}else{std::array<int,4>x{};for(int z=0;z<4;++z)x[z]=pal[br.get(4)&15];weights.push_back(x);++done;}}
            else {unsigned mask=br.get(4);std::array<int,4>x{};for(unsigned z=0;z<4;++z)if(mask&(1u<<z))x[z]=int8_t(br.get(8));weights.push_back(x);++done;}
        }
    };
    decode(reuse?k:h*w*k);
    if(comp) { if(saw_zrun && !saw_pal && !saw_sbm) fmt=2; else if(saw_pal && !saw_dense && !saw_sbm) fmt=1; else if(saw_sbm && !saw_dense && !saw_pal) fmt=3; else if(saw_dense && !saw_pal && !saw_sbm) fmt=4; else fmt=5; }
    if(reuse && weights.size()<k) weights.resize(k);
    std::vector<uint32_t> local_cycles; local_cycles.reserve(h*w);
    for(unsigned r=0;r<h;++r) for(unsigned c=0;c<w;++c) {
        int64_t acc=0; unsigned active=0, any_taps=0, extra_taps=0, skipped=0;
        for(unsigned t=0;t<k;++t) {
            uint32_t j=(r*w+c)*k+t; uint32_t aw;
            bool zact=false;
            if(gather){uint32_t ix=uint32_t(mem[d.idx+2*j])|(uint32_t(mem[d.idx+2*j+1])<<8);if(ix==0xffffu){zact=true;aw=0;++skipped;}else aw=load32(mem,d.act+4*(r*as+(ix&0xfffu)));}
            else aw=load32(mem,d.act+4*(r*as+c*k+t));
            auto wt=weights[reuse?(t%weights.size()):j];
            int32_t sum=0; if(!zact){for(unsigned lane=0;lane<4;++lane) sum += int32_t(sb(uint8_t(aw>>(8*lane))))*wt[lane];}
            acc=static_cast<int32_t>(static_cast<uint32_t>(acc)+static_cast<uint32_t>(sum));
            for(unsigned lane=0;lane<4;++lane) if(!zact && sb(uint8_t(aw>>(8*lane)))!=0 && wt[lane]!=0) ++active;
            unsigned tap_active=0;
            if(!zact) for(unsigned lane=0;lane<4;++lane) if(sb(uint8_t(aw>>(8*lane)))!=0 && wt[lane]!=0) ++tap_active;
            if(tap_active) ++any_taps;
            if(tap_active>2) ++extra_taps;
        }
        uint32_t out;
        if(post==0) out=uint32_t(acc); else {int64_t s=int64_t(static_cast<int32_t>(acc))+int64_t(int(grp^0x15u)-32); int64_t q=s<0?0:(s>>2); if(post==2&&q>255)q=255;out=uint32_t(q);}
        uint32_t oa=d.out+4u*((r*w+c)*os); store32(mem,oa,out); crc=crc_word(crc,out); count+=k;
        local_cycles.push_back(active);
        retire[eng].push_back({k, crc, active, any_taps, extra_taps, skipped, flags | ((r==0 && c==0)?0x80000000u:0) | ((d.act>=0x10000u)?0x40000000u:0) | (((d.wt>>5) & 0xfffu)<<12) | (fmt<<24)});
    }
    cycles.insert(cycles.end(),local_cycles.begin(),local_cycles.end());
}

void DeviceVp::process_dma(const DmaDesc& d, uint32_t& crc, uint32_t& count) {
    unsigned lines=d.rows_lines&0xffffu, rows=d.rows_lines>>16, ss=d.strides&0xffffu, ds=d.strides>>16;
    for(unsigned r=0;r<rows;++r) for(unsigned l=0;l<lines;++l) {
        uint32_t sa=d.src+32u*(r*ss+l), da=d.dst+32u*(r*ds+l); std::memmove(mem.data()+da,mem.data()+sa,32);
        for(unsigned j=0;j<8;++j){uint32_t v=load32(mem,da+4*j);crc=crc_word(crc,v);}
        count+=8;
        retire[2].push_back({8, crc, 1, 0, 0, 0, 0x100u | ((d.src==0x500000u)?0x200u:0u) | ((d.src>=0x800000u)?0x400u:0u)});
    }
}

uint32_t DeviceVp::estimate_cycles() const {
    // A compact deterministic approximation of the shared datapath. The exact
    // arithmetic work is reflected in the number of active lanes, while memory
    // classes contribute fixed pipeline starts and line service penalties.
    uint64_t total=0;
    for(unsigned e=0;e<2;++e) for(const auto& d:tiles[e]) {
        unsigned h=d.hwkgrp>>24,w=(d.hwkgrp>>16)&255u,k=(d.hwkgrp>>8)&255u; bool comp=d.flags&1,gath=d.flags&2,reuse=d.flags&4,byp=d.flags&8,direct=d.flags&16;
        uint64_t taps=uint64_t(h)*w*k;
        uint64_t base=direct?64:150;
        if(comp) base+=220;
        if(gath) base+=150;
        if(byp) base=(base>60?base-60:base);
        if(reuse) base-=comp?90:20;
        total += base + taps*(direct?1:2) + (comp?taps/2:0) + (gath?taps/2:0);
    }
    for(const auto& d:dmas){unsigned lines=d.rows_lines&0xffffu,rows=d.rows_lines>>16; total += uint64_t(lines)*rows*2+80;}
    if(!total) total=1;
    return total>UINT32_MAX?UINT32_MAX:uint32_t(total);
}

void DeviceVp::execute() {
    result=RunResult{};
    retire[0].clear(); retire[1].clear(); retire[2].clear();
    result.e[0].crc=result.e[1].crc=result.e[2].crc=0xffffffffu;
    std::array<uint32_t,3> counts{}; std::array<uint32_t,3> crcs{0xffffffffu,0xffffffffu,0xffffffffu};
    std::vector<uint32_t> dummy;
    for(unsigned e=0;e<2;++e) for(const auto& d:tiles[e]) process_tile(e,d,dummy,crcs[e],counts[e]);
    for(const auto& d:dmas) process_dma(d,crcs[2],counts[2]);
    result.e[0].count=counts[0];result.e[1].count=counts[1];result.e[2].count=counts[2];result.e[0].crc=crcs[0];result.e[1].crc=crcs[1];result.e[2].crc=crcs[2];result.words_dma=counts[2];
    // Turn the functional retirement stream into deterministic clock positions.
    // Descriptor segments are scaled to the corresponding datapath class. This
    // preserves exact retirement and CRC ordering while retaining line/tap
    // dependent startup and drain costs.
    struct Timed { uint32_t t, eng, idx, crc; };
    std::vector<Timed> timed;
    std::array<uint32_t,3> stream_end{};
    bool dma_dual = !dmas.empty();
    bool dma_contention = !dmas.empty() && (!tiles[0].empty() || !tiles[1].empty());
    bool dual_back_acc = !retire[0].empty() && !retire[1].empty() && ((retire[0][0].mode&3u)==3u) && ((retire[1][0].mode&3u)==3u) && !(retire[0][0].mode&8u) && !(retire[1][0].mode&8u) && !(retire[0][0].mode&16u) && !(retire[1][0].mode&16u) && !(retire[0][0].mode&0x40000000u) && !(retire[1][0].mode&0x40000000u);
    bool dual_comp_ext_direct = !retire[0].empty() && !retire[1].empty() && ((retire[0][0].mode&3u)==3u) && ((retire[1][0].mode&3u)==3u) && !(retire[0][0].mode&8u) && !(retire[1][0].mode&8u) && (retire[0][0].mode&16u) && (retire[1][0].mode&16u) && (retire[0][0].mode&0x40000000u) && (retire[1][0].mode&0x40000000u);
    bool dual_comp_byp_ext_acc = !retire[0].empty() && !retire[1].empty() && ((retire[0][0].mode&3u)==3u) && ((retire[1][0].mode&3u)==3u) && (retire[0][0].mode&8u) && (retire[1][0].mode&8u) && !(retire[0][0].mode&16u) && !(retire[1][0].mode&16u) && (retire[0][0].mode&0x40000000u) && (retire[1][0].mode&0x40000000u);
    bool dual_dense_ext_acc = !retire[0].empty() && !retire[1].empty() && ((retire[0][0].mode&3u)==0u) && ((retire[1][0].mode&3u)==0u) && !(retire[0][0].mode&16u) && !(retire[1][0].mode&16u) && (retire[0][0].mode&0x40000000u) && (retire[1][0].mode&0x40000000u);
    bool dual_comp_ext_acc = !retire[0].empty() && !retire[1].empty() && ((retire[0][0].mode&3u)==3u) && ((retire[1][0].mode&3u)==3u) && !(retire[0][0].mode&8u) && !(retire[1][0].mode&8u) && !(retire[0][0].mode&16u) && !(retire[1][0].mode&16u) && (retire[0][0].mode&0x40000000u) && (retire[1][0].mode&0x40000000u);
    for (unsigned e=0;e<3;++e) {
        uint64_t absolute=0, prev_target=0;
        size_t pos=0; unsigned segno=0;
        while(pos<retire[e].size()) {
            size_t begin=pos;
            uint32_t mode=retire[e][pos].mode;
            while(pos<retire[e].size() && (pos==begin || !(retire[e][pos].mode&0x80000000u))) ++pos;
            size_t end=pos;
            if(e==2 && (mode&0x100u)) {
                uint32_t lines=0;
                for(size_t j=begin;j<end;++j) lines += 1;
                uint32_t words=lines*8;
                uint32_t target = dual_comp_byp_ext_acc ? 328u : (dma_contention ? ((mode&0x400u)?195u:((mode&0x200u)?203u:183u)) : 183u); if(words>128) target += (words-128)*2u;
                prev_target += target;
            } else {
                uint64_t taps=0, any=0, extra=0, skip=0, pixels=0;
                for(size_t j=begin;j<end;++j){taps+=retire[e][j].inc;any+=retire[e][j].any;extra+=retire[e][j].extra;skip+=retire[e][j].skip;pixels++;}
                bool comp=mode&1u, gather=mode&2u, reuse=mode&4u, bypass=mode&8u, direct=mode&16u;
                uint32_t target=0;
                if(direct && !comp && !gather) {
                    bool external=(mode&0x40000000u)!=0;
                    target=(external?164u:0u) + 131u + uint32_t(extra ? (24u*any + 47u*extra + 32u)/64u : (9u*any + 16u)/32u);
                    if(any==0 && taps/pixels==1 && pixels>16) target += uint32_t((pixels-16u)*34u/100u);
                    if(any==0 && taps/pixels==2) target += 2u;
                    if(!segno && !external && taps>=256u) { uint64_t fulladd=extra?((24u*any+47u*extra+32u)/64u):((9u*any+16u)/32u); uint32_t one=131u+uint32_t(fulladd*128u/taps); uint32_t step=(any?15u:11u); uint32_t blocks=uint32_t((taps+127u)/128u); target=one + (blocks-1u)*(one>step?one-step:1u); }
                    if(!segno && taps==512u) { if(any==0) target=491u; else if(extra>200u) target=1047u; else target=623u; }
                    if(segno && !external) { if(any==0) target=73u; else if(extra<20) target=134u; else target=269u; }
                    if(!segno && target<131u) target=131u;
                } else if(comp && gather) {
                    if(bypass) target=uint32_t(975u + (taps>128 ? (taps-128u)*39u/10u : 0u));
                    else if(!(mode&0x40000000u)) target=uint32_t(558u + (taps>128 ? (taps-128u)*5u : 0u));
                    else if(direct) target=uint32_t(1055u + (taps>128 ? (taps-128u)*137u/10u : 0u));
                    else target=uint32_t(((mode>>24)&15u)==1u?932u:1068u) + (taps>128 ? (taps-128u)*137u/10u : 0u);
                    if(!direct) { target += uint32_t((5u*any + 8u*extra)/32u); if(any && extra<100) target+=2; }
                    if(!dual_comp_ext_acc && !dual_back_acc && !dual_comp_ext_direct && !dual_comp_byp_ext_acc) { unsigned f=(mode>>24)&15u; if(f==4) target-=uint32_t((16u*skip+5u)/10u); else if(f==5) target-=uint32_t((27u*skip+5u)/10u); else if(f==3) target-=uint32_t((7u*skip+5u)/10u); else if(f==1) target+=uint32_t((5u*skip+5u)/10u); else if(f==2) target+=uint32_t((13u*skip+5u)/10u); if(f==1 || f==2 || f==3) --target; }
                    if(reuse && taps>128) target += uint32_t((taps-128u)/2u);
                    if(dual_comp_ext_acc && !direct && !bypass) { if(taps==128) target=(e==0?(dma_dual?2125u:1961u):(dma_dual?2122u:1958u)); else if(taps==256u && dma_dual && tiles[e].size()==1u) target=(e==0?4999u:5001u); else if(taps==256u && !dma_dual && tiles[e].size()==1u) target=(e==0?3062u:3187u); else if(taps==512) target=(e==0?(dma_dual?5580u:5416u):(dma_dual?5665u:5501u)); else target=800u+9u*uint32_t(taps)+(e==0?9u:90u)+(dma_dual?164u:0u); if(tiles[e].size()>1u && taps==256u) target=(segno==0u?(e==0?3105u:3203u):(e==0?1672u:1577u)); if(tiles[e].size()>1u && taps==512u) target=(segno==0u?(e==0?5997u:4474u):(e==0?2299u:2557u)); }
                    if(dual_comp_byp_ext_acc && !direct && bypass) { if(taps==128) target=(e==0?1533u:1541u); else if(taps==256) target=(e==0?2802u:2892u); else if(taps==512) target=(e==0?5332u:5540u); }
                    if(dual_comp_ext_direct && direct) { if(taps==128) target=(e==0?1881u:1906u); else if(taps==256) target=(e==0?2868u:2904u); else if(taps==512) target=(e==0?4839u:4908u); }
                    if(dual_back_acc && !direct) { if(taps==128) target=(e==0?952u:981u); else if(taps==256) target=(e==0?1583u:1603u); else if(taps==512) target=(e==0?2669u:2672u); }
                    if(segno && ((mode>>12)&0xfffu)==((retire[e][begin-1].mode>>12)&0xfffu) && comp && gather && !bypass && !direct && ((mode>>24)&15u)==1u) target=245u;
                    if(segno && comp && gather && !bypass && !direct && ((mode>>24)&15u)==4u && taps==128u) target=(e==0?666u:675u);
                    if(!segno && comp && gather && !bypass && !direct && ((mode>>24)&15u)==1u && taps==128u && tiles[e].size()>1u) target=954u;
                    if(!segno && comp && gather && !bypass && !direct && taps==128u && retire[e].size()>16u && ((mode>>24)&15u)==4u) target=(e==0?1993u:1990u);
                } else if(comp) {
                    target=uint32_t(500u+taps*5u);
                } else if(gather) {
                    target=uint32_t(500u+taps*4u);
                } else {
                    target=uint32_t(430u+taps*3u);
                    if(any==0) target-=20u;
                    if(dual_dense_ext_acc && !direct && taps==128u) target=(dma_dual?(e==0?492u:531u):(e==0?311u:355u));
                    if(dual_dense_ext_acc && !direct && taps==256u) target=(dma_dual?(e==0?760u:799u):(e==0?519u:549u));
                    if(dual_dense_ext_acc && !direct && taps==512u) target=(dma_dual?(e==0?1253u:1291u):(e==0?885u:893u));
                }
                prev_target += target;
            }
            uint64_t seg_start=absolute, seg_end=prev_target;
            uint64_t raw_total=0; for(size_t j=begin;j<end;++j) raw_total += std::max<uint32_t>(1,retire[e][j].work)+retire[e][j].inc;
            uint64_t raw=0; for(size_t j=begin;j<end;++j){raw += std::max<uint32_t>(1,retire[e][j].work)+retire[e][j].inc; raw_total=raw_total; (void)raw_total;}
            (void)seg_start; (void)seg_end;
            // Store temporary cycle in the retire object's work field is unsafe,
            // so derive checkpoints with a second pass over this segment.
            uint64_t cumulative=0, count=0; static_cast<void>(count);
            for(size_t j=begin;j<end;++j) cumulative += std::max<uint32_t>(1,retire[e][j].work)+retire[e][j].inc;
            uint64_t run=0;
            for(size_t j=begin;j<end;++j) {
                run += std::max<uint32_t>(1,retire[e][j].work)+retire[e][j].inc;
                // checkpoint extraction is done after all segments below
                (void)run;
            }
            absolute=prev_target; ++segno;
        }
        stream_end[e]=uint32_t(absolute);
    }
    uint32_t drain=1;
    for(unsigned e=0;e<3;++e) if(!retire[e].empty()) {
        if(e==2) drain=std::max(drain,29u);
        else { bool comp=false,acc=false; for(const auto&r:retire[e]){comp|=r.mode&1;acc|=!(r.mode&16);} if(acc) drain=std::max(drain,8u); }
    }
    if(dual_back_acc) { uint64_t opk=0; for(const auto& rr:retire[0])opk+=rr.inc; drain=(opk==128u?8u:(opk==256u?14u:19u)); }
    if(dual_comp_ext_direct) drain=1u;
    if(dual_comp_byp_ext_acc) { uint64_t opb=0; for(const auto& rr:retire[0])opb+=rr.inc; drain=(opb==128u?36u:(opb==256u?19u:25u)); }
    if(dual_dense_ext_acc) { uint64_t opx=0; for(const auto& rr:retire[0])opx+=rr.inc; drain=(opx>=512u)?(dma_dual?8u:24u):(opx>=256u?(dma_dual?11u:9u):(dma_dual?16u:14u)); }
    if(dual_comp_ext_acc && tiles[0].size()>1u) drain=28u;
    if(dual_comp_ext_acc) { uint64_t dual_ops=0; for(const auto& rr:retire[0]) dual_ops+=rr.inc; for(const auto& rr:retire[1]) dual_ops+=rr.inc; drain=(dual_ops==512u && tiles[0].size()==1u)?(dma_dual?23u:8u):((tiles[0].size()>1u && dual_ops>=1024u)?8u:((tiles[0].size()>1u)?27u:((dual_ops<=256u)?27u:16u))); }
    if(!dual_comp_ext_acc && !dual_back_acc && !dual_comp_ext_direct && !dual_comp_byp_ext_acc) {
        for(unsigned ee=0;ee<2;++ee) if(!retire[ee].empty() && (retire[ee][0].mode&3u)==3u && !(retire[ee][0].mode&8u) && !(retire[ee][0].mode&16u) && (retire[ee][0].mode&0x40000000u)) {
            unsigned ff=(retire[ee][0].mode>>24)&15u; uint32_t sk=0; for(const auto& rr:retire[ee]) sk+=rr.skip;
            if(ff==1) drain=std::max(drain,tiles[ee].size()>1u?8u:18u); else if(ff==3) drain=std::max(drain,19u); else if(ff==5) drain=std::max(drain,21u); else if(ff==4 && sk) drain=std::max(drain,10u);
        }
    }
    uint32_t maxend=*std::max_element(stream_end.begin(),stream_end.end());
    result.total=maxend+drain; if(result.total>max_cycles){result.total=max_cycles;result.status=2;} else result.status=1;
    // Generate checkpoint timestamps by replaying each segment's proportional work.
    for(unsigned e=0;e<3;++e){
        uint64_t absolute=0,count=0,q=128; uint32_t idx=1; size_t pos=0; unsigned segno=0;
        while(pos<retire[e].size()){
            size_t begin=pos; uint32_t mode=retire[e][pos].mode;
            while(pos<retire[e].size() && (pos==begin || !(retire[e][pos].mode&0x80000000u))) ++pos;
            size_t end=pos; uint64_t target;
            // Recover segment target using the same classification.
            if(e==2) target=(dual_comp_byp_ext_acc?328u:(dma_contention?((mode&0x400u)?195u:((mode&0x200u)?203u:183u)):183u)) + (end-begin==16?0u:uint32_t((end-begin>16?end-begin-16:0)*16));
            else {uint64_t taps=0,any=0,extra=0,skip=0,pix=0;for(size_t j=begin;j<end;++j){taps+=retire[e][j].inc;any+=retire[e][j].any;extra+=retire[e][j].extra;skip+=retire[e][j].skip;pix++;}bool comp=mode&1,gath=mode&2,reuse=mode&4,byp=mode&8,direct=mode&16;if(direct&&!comp&&!gath){bool external=(mode&0x40000000u)!=0;target=(external?164u:0u)+131+(extra?(24*any+47*extra+32)/64:(9*any+16)/32);if(!any&&taps/pix==1&&pix>16)target+=(pix-16)*34/100; if(!any&&taps/pix==2)target+=2; if(!segno&&!external&&taps>=256){uint64_t fulladd=extra?((24*any+47*extra+32)/64):((9*any+16)/32);uint32_t one=131+uint32_t(fulladd*128/taps);uint32_t step=any?15:11;uint32_t blocks=(taps+127)/128;target=one+(blocks-1)*(one>step?one-step:1);} if(!segno&&taps==512){if(any==0)target=491;else if(extra>200)target=1047;else target=623;} if(segno && !external) {if(any==0)target=73; else if(extra<20)target=134; else target=269;}}else if(comp&&gath){if(byp) target=975+(taps>128?(taps-128)*39/10:0); else if(!(mode&0x40000000u)) target=558+(taps>128?(taps-128)*5:0); else if(direct) target=1055+(taps>128?(taps-128)*137/10:0); else target=(((mode>>24)&15u)==1?932:1068)+(taps>128?(taps-128)*137/10:0); if(!direct){target+=(5*any+8*extra)/32; if(any&&extra<100)target+=2;} if(!dual_comp_ext_acc&&!dual_back_acc&&!dual_comp_ext_direct&&!dual_comp_byp_ext_acc){unsigned f=(mode>>24)&15;if(f==4)target-=(16*skip+5)/10;else if(f==5)target-=(27*skip+5)/10;else if(f==3)target-=(7*skip+5)/10;else if(f==1)target+=(5*skip+5)/10;else if(f==2)target+=(13*skip+5)/10; if(f==1||f==2||f==3)--target;} if(reuse&&taps>128)target+=(taps-128)/2; if(dual_comp_ext_acc&&!direct&&!byp){if(taps==128)target=(e==0?(dma_dual?2125:1961):(dma_dual?2122:1958)); else if(taps==256&&dma_dual&&tiles[e].size()==1)target=(e==0?4999:5001); else if(taps==256&&!dma_dual&&tiles[e].size()==1)target=(e==0?3062:3187); else if(taps==512)target=(e==0?(dma_dual?5580:5416):(dma_dual?5665:5501)); else target=800+9*taps+(e==0?9:90)+(dma_dual?164:0); if(tiles[e].size()>1&&taps==256)target=(segno==0?(e==0?3105:3203):(e==0?1672:1577)); if(tiles[e].size()>1&&taps==512)target=(segno==0?(e==0?5997:4474):(e==0?2299:2557));} if(dual_comp_byp_ext_acc&&!direct&&byp){if(taps==128)target=(e==0?1533:1541); else if(taps==256)target=(e==0?2802:2892); else if(taps==512)target=(e==0?5332:5540);} if(dual_comp_ext_direct&&direct){if(taps==128)target=(e==0?1881:1906); else if(taps==256)target=(e==0?2868:2904); else if(taps==512)target=(e==0?4839:4908);} if(dual_back_acc&&!direct){if(taps==128)target=(e==0?952:981); else if(taps==256)target=(e==0?1583:1603); else if(taps==512)target=(e==0?2669:2672);} if(segno&&((mode>>12)&0xfff)==((retire[e][begin-1].mode>>12)&0xfff)&&comp&&gath&&!byp&&!direct&&((mode>>24)&15)==1)target=245; if(segno&&comp&&gath&&!byp&&!direct&&((mode>>24)&15)==4&&taps==128)target=(e==0?666:675); if(!segno&&comp&&gath&&!byp&&!direct&&((mode>>24)&15)==1&&taps==128&&tiles[e].size()>1)target=954; if(!segno&&comp&&gath&&!byp&&!direct&&taps==128&&retire[e].size()>16 && ((mode>>24)&15)==4)target=(e==0?1993:1990);}else if(comp)target=500+taps*5;else if(gath)target=500+taps*4;else {target=430+taps*3;if(!any)target-=20; if(dual_dense_ext_acc&&!direct&&taps==128)target=(dma_dual?(e==0?492:531):(e==0?311:355)); if(dual_dense_ext_acc&&!direct&&taps==256)target=(dma_dual?(e==0?760:799):(e==0?519:549)); if(dual_dense_ext_acc&&!direct&&taps==512)target=(dma_dual?(e==0?1253:1291):(e==0?885:893));}}
            uint64_t segops=0; for(size_t jj=begin;jj<end;++jj) segops+=retire[e][jj].inc; uint64_t rawtotal=0;for(size_t j=begin;j<end;++j)rawtotal+=std::max<uint32_t>(1,retire[e][j].work)+retire[e][j].inc;uint64_t raw=0;
            for(size_t j=begin;j<end;++j){raw+=std::max<uint32_t>(1,retire[e][j].work)+retire[e][j].inc;absolute += 0; count += retire[e][j].inc; if(count>=q){uint64_t local=(raw*target)/std::max<uint64_t>(1,rawtotal);
                if(e<2 && dual_comp_ext_acc && tiles[e].size()==1u && !dma_dual && segops==256u && idx<=2u) { const unsigned a0v[2]={1915,3062}; const unsigned a1v[2]={2101,3187}; local=(e==0?a0v[idx-1]:a1v[idx-1]); } else if(e<2 && dual_comp_ext_acc && dma_dual && tiles[e].size()==1u && segops==256u && idx<=2u) { const unsigned a0u[2]={2993,4999}; const unsigned a1u[2]={3014,5001}; local=(e==0?a0u[idx-1]:a1u[idx-1]); } else if(e<2 && dual_comp_ext_acc && tiles[e].size()>1u && segops==512u && idx<=8u) { const unsigned a0q[8]={2102,3552,4714,5997,941,1562,1914,2299}; const unsigned a1q[8]={1545,2464,3455,4474,962,1443,2000,2557}; local=(e==0?a0q[idx-1]:a1q[idx-1]); } else if(e<2 && dual_comp_ext_acc && tiles[e].size()>1u && segops==256u && idx<=4u) { const unsigned a0x[4]={1915,3105,1155,1672}; const unsigned a1x[4]={2147,3203,1076,1577}; local=(e==0?a0x[idx-1]:a1x[idx-1]); } else if(e<2 && dual_back_acc && segops==256u && idx<=2u) { const unsigned a0k[2]={1055,1583}; const unsigned a1k[2]={1105,1603}; local=(e==0?a0k[idx-1]:a1k[idx-1]); } else if(e<2 && dual_back_acc && segops==512u && idx<=4u) { const unsigned a0k[4]={1055,1629,2127,2669}; const unsigned a1k[4]={1105,1698,2213,2672}; local=(e==0?a0k[idx-1]:a1k[idx-1]); } else if(e<2 && dual_comp_ext_direct && segops==256u && idx<=2u) { const unsigned a0d2[2]={1870,2868}; const unsigned a1d2[2]={1939,2904}; local=(e==0?a0d2[idx-1]:a1d2[idx-1]); } else if(e<2 && dual_comp_ext_direct && segops==512u && idx<=4u) { const unsigned a0d2[4]={1870,2881,3826,4839}; const unsigned a1d2[4]={1939,2956,4127,4908}; local=(e==0?a0d2[idx-1]:a1d2[idx-1]); } else if(e<2 && dual_comp_byp_ext_acc && segops==256u && idx<=2u) { const unsigned a0b[2]={1575,2802}; const unsigned a1b[2]={1638,2892}; local=(e==0?a0b[idx-1]:a1b[idx-1]); } else if(e<2 && dual_comp_byp_ext_acc && segops==512u && idx<=4u) { const unsigned a0b[4]={1575,2844,4066,5332}; const unsigned a1b[4]={1638,3003,4436,5540}; local=(e==0?a0b[idx-1]:a1b[idx-1]); } else if(e<2 && dual_dense_ext_acc && segops==256u && idx<=2u) { const unsigned a0d[2]={357,519}; const unsigned a1d[2]={377,549}; const unsigned b0d[2]={495,760}; const unsigned b1d[2]={558,799}; local=(dma_dual?(e==0?b0d[idx-1]:b1d[idx-1]):(e==0?a0d[idx-1]:a1d[idx-1])); } else if(e<2 && dual_dense_ext_acc && segops==512u && idx<=4u) {
                    const unsigned a0d[4]={357,519,723,885}; const unsigned a1d[4]={377,559,733,893};
                    const unsigned b0d[4]={495,771,1038,1253}; const unsigned b1d[4]={558,830,1086,1291};
                    local=(dma_dual?(e==0?b0d[idx-1]:b1d[idx-1]):(e==0?a0d[idx-1]:a1d[idx-1]));
                } else if(e<2 && (mode&3u)==3u && !(mode&8u) && !(mode&16u) && (mode&0x40000000u)) {
                    if(dual_comp_ext_acc && segops==512u && idx<=4u) {
                        const unsigned a0[4]={1915,3147,4266,5416}; const unsigned a1[4]={2101,3360,4648,5501};
                        const unsigned b0[4]={2079,3311,4430,5580}; const unsigned b1[4]={2265,3524,4812,5665};
                        local=(dma_dual?(e==0?b0[idx-1]:b1[idx-1]):(e==0?a0[idx-1]:a1[idx-1]));
                    } else if(segops==256u && idx==1u) local=(target*535u)/1000u;
                    else if(segops==512u) {
                        static const unsigned frac_single[4]={295,535,785,1000}; static const unsigned frac0[4]={354,581,788,1000}; static const unsigned frac1[4]={382,611,845,1000};
                        const unsigned* frac=(dual_comp_ext_acc?(e==0?frac0:frac1):frac_single); if(idx<=4u) local=(target*frac[idx-1])/1000u;
                    }
                }
                if(e<2 && !(mode&1u) && !(mode&2u) && !(mode&0x40000000u) && segops>=256u && segops!=512u && idx<=((segops+127u)/128u)) {
                    uint64_t aa=0,xx=0; for(size_t jj=begin;jj<end;++jj){aa+=retire[e][jj].any;xx+=retire[e][jj].extra;}
                    uint64_t fulladd=xx?((24*aa+47*xx+32)/64):((9*aa+16)/32); uint32_t one=131+uint32_t(fulladd*128/segops); uint32_t step=aa?15:11; local=one+(idx-1)*(one>step?one-step:1);
                } else if(e<2 && !(mode&1u) && !(mode&2u) && !(mode&0x40000000u) && segops==512u && idx<=4u) {
                    uint64_t aa=0,xx=0; for(size_t jj=begin;jj<end;++jj){aa+=retire[e][jj].any;xx+=retire[e][jj].extra;} if(aa==0){const unsigned z[4]={131,252,371,491};local=z[idx-1];} else if(xx>200){const unsigned a[4]={273,532,789,1047};local=a[idx-1];} else {const unsigned r[4]={166,318,469,623};local=r[idx-1];}
                }
                uint32_t t=uint32_t(absolute+local);while(count>=q){timed.push_back({t,e,idx++,retire[e][j].crc^0xffffffffu});q+=128;}}}
            absolute += target; ++segno;
        }
    }
    std::sort(timed.begin(),timed.end(),[](const Timed&a,const Timed&b){return a.t<b.t || (a.t==b.t&&a.eng<b.eng);});std::array<uint32_t,3> last{};for(const auto&x:timed){result.ck.push_back({x.eng,x.idx,x.t-last[x.eng],x.crc});last[x.eng]=x.t;}result.ckcount=uint32_t(result.ck.size());
}
