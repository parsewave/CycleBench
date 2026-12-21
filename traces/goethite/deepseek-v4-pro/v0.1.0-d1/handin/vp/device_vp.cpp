#include "device_vp.h"
#include <algorithm>
#include <cstring>
#include <functional>

namespace {
constexpr uint32_t MEMORY_SIZE = 1u << 24;
constexpr uint32_t CONTROL = 0x10000000u;
constexpr std::array<int,16> RESET_PALETTE = {0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};

inline uint32_t get_u32(const unsigned char* p) {
    return uint32_t(p[0]) | (uint32_t(p[1])<<8) | (uint32_t(p[2])<<16) | (uint32_t(p[3])<<24);
}
inline void put_u32(unsigned char* p, uint32_t v) {
    p[0]=uint8_t(v); p[1]=uint8_t(v>>8); p[2]=uint8_t(v>>16); p[3]=uint8_t(v>>24);
}
inline int8_t signed_byte(unsigned char b) {
    int v=b; return v>=128 ? int8_t(v-256) : int8_t(v);
}
} // namespace

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_module(name) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
    mem_.assign(MEMORY_SIZE, 0);
}

void DeviceVp::reset() {
    std::fill(mem_.begin(), mem_.end(), 0);
    tiles_[0].clear(); tiles_[1].clear(); dmas_.clear();
    checkpoints_.clear();
    counts_={0,0,0}; crcs_={0,0,0};
    total_cycles_=0; status_=0;
    palette_init_[0]=palette_init_[1]=false; epoch_[0]=epoch_[1]=0;
    reset_done_=true; started_=false;
}

void DeviceVp::write_memory(uint32_t addr, const unsigned char* data, unsigned len) {
    if (addr >= MEMORY_SIZE || len > MEMORY_SIZE-addr) return;
    std::memcpy(mem_.data()+addr, data, len);
}
void DeviceVp::read_memory(uint32_t addr, unsigned char* data, unsigned len) const {
    if (addr >= MEMORY_SIZE || len > MEMORY_SIZE-addr) { std::memset(data,0,len); return; }
    std::memcpy(data, mem_.data()+addr, len);
}
uint32_t DeviceVp::get32(uint32_t addr) const {
    if (addr >= MEMORY_SIZE || addr+4 > MEMORY_SIZE) return 0;
    return get_u32(mem_.data()+addr);
}
uint32_t DeviceVp::read_word_at(uint32_t addr) const { return get32(addr); }
int8_t DeviceVp::sbyte(unsigned char b) const { return signed_byte(b); }

void DeviceVp::crc_byte(Crc& c, unsigned char b) {
    c.empty=false;
    c.state ^= uint32_t(b);
    for (int i=0;i<8;++i) {
        c.state = (c.state>>1) ^ (c.state&1u ? 0xedb88320u : 0u);
    }
}
uint32_t DeviceVp::crc_final(Crc& c) const { return c.empty ? 0u : c.state ^ 0xffffffffu; }
void DeviceVp::crc_word(Crc& c, uint32_t v) {
    crc_byte(c, uint8_t(v)); crc_byte(c,uint8_t(v>>8)); crc_byte(c,uint8_t(v>>16)); crc_byte(c,uint8_t(v>>24));
}

bool DeviceVp::decode_packet(unsigned eng, uint32_t wt, uint32_t& bit, std::array<int8_t,4>& v) {
    auto& pal=palette_[eng];
    if (!palette_init_[eng]) { pal=RESET_PALETTE; palette_init_[eng]=true; epoch_[eng]=0; }
    auto get=[&](unsigned n)->uint32_t {
        uint32_t val=0;
        for (unsigned i=0;i<n;++i) {
            uint32_t a=wt+(bit>>3);
            if (a>=MEMORY_SIZE) return val;
            val |= uint32_t((mem_[a]>>(bit&7))&1u)<<i;
            ++bit;
        }
        return val;
    };
    uint32_t tag=get(2);
    if (tag==0) {
        for (int i=0;i<4;++i) v[i]=sbyte(uint8_t(get(8)));
        return true;
    } else if (tag==1) {
        v.fill(0);
        return true;
    } else if (tag==2) {
        if (get(1)==1) {
            uint32_t base=get(4);
            for (int i=0;i<4;++i) pal[(base+i)&15]=sbyte(uint8_t(get(8)));
            epoch_[eng]=(epoch_[eng]+1)&15;
            return false;
        } else {
            for (int i=0;i<4;++i) v[i]=pal[get(4)&15];
            return true;
        }
    } else {
        uint32_t mask=get(4);
        v.fill(0);
        for (int i=0;i<4;++i) if (mask&(1u<<i)) v[i]=sbyte(uint8_t(get(8)));
        return true;
    }
}

int DeviceVp::run_model() {
    checkpoints_.clear();
    std::array<Crc,3> crcstream; crcstream[0]={}; crcstream[1]={}; crcstream[2]={};
    std::array<uint32_t,3> retired{0,0,0};
    std::array<uint32_t,3> last_cp_time{0,0,0};
    std::array<std::vector<Checkpoint>,3> cps;
    struct Event { uint32_t eng; uint32_t at; uint32_t crc; };
    std::vector<Event> events;

    auto record=[&](unsigned eng, uint32_t units, uint32_t at, Crc& c) {
        uint32_t before=retired[eng];
        retired[eng]+=units;
        uint32_t crc=crc_final(c);
        events.push_back({eng,at,crc});
        uint32_t next=((before/128u)+1u)*128u;
        while (before<next && retired[eng]>=next) {
            Checkpoint cp;
            cp.eng=eng; cp.idx=next/128u;
            cp.delta=at>last_cp_time[eng]?at-last_cp_time[eng]:1u;
            cp.crc=crc;
            cps[eng].push_back(cp);
            last_cp_time[eng]=at;
            before=next; next+=128u;
        }
    };

    for (unsigned eng=0; eng<2; ++eng) {
        palette_[eng]=RESET_PALETTE; palette_init_[eng]=true; epoch_[eng]=0;
        uint32_t local_time=7;
        for (const auto& td : tiles_[eng]) {
            const uint32_t taps=uint32_t(td.h)*uint32_t(td.w)*uint32_t(td.k);
            const uint32_t pixels=uint32_t(td.h)*uint32_t(td.w);
            std::vector<std::array<int8_t,4>> comp;
            if (td.comp) {
                uint32_t bitpos=0, remaining=0;
                auto get=[&](unsigned n)->uint32_t {
                    uint32_t v=0;
                    for (unsigned i=0;i<n;++i) {
                        uint32_t a=td.wt+((bitpos>>3)&0xffffffu);
                        if (a>=MEMORY_SIZE) break;
                        v |= uint32_t((mem_[a]>>(bitpos&7))&1u)<<i;
                        ++bitpos;
                    }
                    return v;
                };
                comp.reserve(td.reuse?uint32_t(td.k):taps);
                for (uint32_t idx=0; idx<(td.reuse?uint32_t(td.k):taps); ++idx) {
                    for (;;) {
                        if (remaining) { comp.push_back({0,0,0,0}); --remaining; break; }
                        uint32_t tag=get(2);
                        if (tag==0) {
                            std::array<int8_t,4> v;
                            for (int i=0;i<4;++i) v[i]=signed_byte(uint8_t(get(8)));
                            comp.push_back(v); break;
                        } else if (tag==1) {
                            uint32_t run=get(4);
                            comp.push_back({0,0,0,0});
                            if (run) remaining=run;
                            break;
                        } else if (tag==2) {
                            if (get(1)) {
                                uint32_t base=get(4);
                                for (int i=0;i<4;++i) palette_[eng][(base+i)&15]=signed_byte(uint8_t(get(8)));
                                epoch_[eng]=(epoch_[eng]+1)&15;
                                continue;
                            } else {
                                std::array<int8_t,4> v;
                                for (int i=0;i<4;++i) v[i]=palette_[eng][get(4)&15];
                                comp.push_back(v); break;
                            }
                        } else {
                            uint32_t mask=get(4); std::array<int8_t,4> v{0,0,0,0};
                            for (int i=0;i<4;++i) if (mask&(1u<<i)) v[i]=signed_byte(uint8_t(get(8)));
                            comp.push_back(v); break;
                        }
                    }
                }
            }
            uint32_t dense_cursor=0;
            for (uint32_t p=0;p<pixels;++p) {
                int32_t acc=0; uint32_t row=p/td.w, col=p%td.w;
                uint32_t n1=0,n2=0;
                for (uint32_t q=0;q<td.k;++q) {
                    uint32_t j=p*td.k+q;
                    uint32_t act_word=0;
                    if (td.gather) {
                        uint32_t raw=uint32_t(get32(td.idx+2*j)&0xffffu);
                        if (raw!=0xffffu) act_word=read_word_at(td.act+4*(row*td.act_row_stride_w+(raw&0xfffu)));
                    } else {
                        act_word=read_word_at(td.act+4*(row*td.act_row_stride_w+col*td.k+q));
                    }
                    std::array<int8_t,4> av{signed_byte(uint8_t(act_word)),signed_byte(uint8_t(act_word>>8)),signed_byte(uint8_t(act_word>>16)),signed_byte(uint8_t(act_word>>24))};
                    std::array<int8_t,4> wv;
                    if (td.comp) wv=comp[td.reuse?q:dense_cursor++];
                    else {
                        uint32_t widx=td.reuse?q:j;
                        uint32_t ww=read_word_at(td.wt+4*widx);
                        wv={signed_byte(uint8_t(ww)),signed_byte(uint8_t(ww>>8)),signed_byte(uint8_t(ww>>16)),signed_byte(uint8_t(ww>>24))};
                    }
                    int32_t p0=int32_t(av[0])*int32_t(wv[0])+int32_t(av[1])*int32_t(wv[1]);
                    int32_t p1=int32_t(av[2])*int32_t(wv[2])+int32_t(av[3])*int32_t(wv[3]);
                    bool active0=(av[0]!=0&&wv[0]!=0)||(av[1]!=0&&wv[1]!=0);
                    bool active1=(av[2]!=0&&wv[2]!=0)||(av[3]!=0&&wv[3]!=0);
                    if (active0) ++n1;
                    if (active1) ++n2;
                    acc += p0+p1;
                }
                uint32_t outv;
                if (td.post==0) outv=uint32_t(acc);
                else {
                    int32_t s=acc + int32_t(((uint32_t(td.ch_grp)^0x15u)-32u));
                    if (td.post==1) s=(s<0)?0:(s>>2);
                    else { if (s<0) s=0; else s=s>>2; if (s>255) s=255; }
                    outv=uint32_t(s);
                }
                crc_word(crcstream[eng], outv);
                uint32_t at=0;
                if (td.direct) {
                    uint32_t base=2+td.k/4;
                    uint32_t extra=(3*(n1+n2))/4;
                    local_time += base + extra;
                    at=local_time;
                    record(eng, td.k, at, crcstream[eng]);
                } else {
                    if ((p%4u)==0u) {
                        uint32_t work=(3*(n1+n2))/4;
                        local_time += 150 + 4u*td.k + (pixels>=64?pixels/16:0u) + work;
                    }
                    at=local_time;
                    record(eng, td.k, at, crcstream[eng]);
                }
            }
        }
    }

    for (const auto& d : dmas_) {
        uint32_t local_time=0;
        uint32_t line_count=0;
        for (uint32_t r=0;r<d.rows;++r) {
            for (uint32_t l=0;l<d.lines_per_row;++l) {
                uint32_t sa=d.src+32*(r*d.src_row_stride_lines+l);
                uint32_t da=d.dst+32*(r*d.dst_row_stride_lines+l);
                Crc& c=crcstream[2]; unsigned char line[32]; read_memory(sa,line,32);
                for (int i=0;i<32;++i) crc_byte(c,line[i]);
                std::copy(line,line+32,mem_.begin()+da);
                if (line_count==0) local_time += 15;
                else if (line_count<16) local_time += 12;
                else local_time += 14;
                ++line_count;
                if ((line_count%16)==0) local_time += 14*(d.lines_per_row==1?uint32_t(r>0):0);
                record(2, 8, local_time, c);
            }
        }
    }

    counts_=retired;
    crcs_[0]=crc_final(crcstream[0]); crcs_[1]=crc_final(crcstream[1]); crcs_[2]=crc_final(crcstream[2]);
    std::stable_sort(events.begin(),events.end(),[](const Event&a,const Event&b){ if(a.at!=b.at)return a.at<b.at; return a.eng<b.eng; });
    (void)events;
    // Recompute absolute arrival times by merging per-engine checkpoint orders.
    std::vector<std::pair<uint32_t,uint32_t>> times[3];
    for (unsigned e=0;e<3;++e) for (auto& cp:cps[e]) times[e].push_back({cp.idx,cp.delta});
    for (unsigned e=0;e<3;++e) {
        uint32_t cum=0;
        for (auto& cp:cps[e]) { cum+=cp.delta; cp.delta=(cum)?cp.delta:0; }
    }
    // cps deltas currently already per-engine intervals; merge by final absolute times.
    struct CItem { uint32_t at; Checkpoint cp; };
    std::vector<CItem> joined;
    for (unsigned e=0;e<3;++e) {
        uint32_t cum=0;
        for (auto& cp:cps[e]) { cum += cp.delta; joined.push_back({cum,cp}); }
    }
    std::stable_sort(joined.begin(),joined.end(),[](const CItem&a,const CItem&b){ if(a.at!=b.at)return a.at<b.at; return a.cp.eng<b.cp.eng; });
    checkpoints_.clear(); for (auto& j:joined) checkpoints_.push_back(j.cp);
    uint32_t latest=0;
    for (unsigned e=0;e<3;++e) { uint32_t cum=0; for (auto& cp:cps[e]) cum+=cp.delta; latest=std::max(latest,cum); }
    total_cycles_=latest+1;
    status_=1;
    return 1;
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    delay=sc_core::SC_ZERO_TIME;
    uint32_t addr=uint32_t(tx.get_address());
    unsigned len=tx.get_data_length();
    unsigned char* data=tx.get_data_ptr();
    if (!data && len) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
    if (tx.get_command()==tlm::TLM_WRITE_COMMAND) {
        if (addr>=MEMORY_SIZE) {
            if (addr==CONTROL && len>=4) {
                uint32_t v=get_u32(data);
                if (v&2u) { reset(); }
                if (v&1u) {
                    if (!reset_done_) reset();
                    run_model();
                    delay=sc_core::sc_time(total_cycles_, sc_core::SC_NS);
                }
            } else if (addr==CONTROL+4 && len>=4) {
                max_cycles_=get_u32(data); if (!max_cycles_) max_cycles_=2000000;
            } else if (addr>=CONTROL+0x20 && addr+len<=CONTROL+0x60 && len>=32) {
                unsigned eng=(addr==CONTROL+0x20)?0:1;
                TileDesc t;
                t.act=get_u32(data); t.wt=get_u32(data+4); t.idx=get_u32(data+8); t.out=get_u32(data+12);
                uint32_t pk=get_u32(data+16); t.h=uint8_t(pk>>24); t.w=uint8_t((pk>>16)&255); t.k=uint8_t((pk>>8)&255); t.ch_grp=uint8_t(pk&255);
                uint32_t str=get_u32(data+20); t.act_row_stride_w=uint16_t(str&0xffffu); t.out_stride_w=uint16_t(str>>16);
                uint32_t flags=get_u32(data+24); t.comp=bool(flags&1u); t.gather=bool((flags>>1)&1u); t.reuse=bool((flags>>2)&1u); t.bypass=bool((flags>>3)&1u); t.direct=bool((flags>>4)&1u); t.post=uint8_t((flags>>5)&3u);
                tiles_[eng].push_back(t);
            } else if (addr==CONTROL+0x60 && len>=20) {
                DmaDesc d;
                d.src=get_u32(data); d.dst=get_u32(data+4); uint32_t pk=get_u32(data+8); d.rows=uint8_t(pk>>16); d.lines_per_row=uint8_t(pk&255);
                uint32_t ss=get_u32(data+12); d.dst_row_stride_lines=uint8_t(ss>>16); d.src_row_stride_lines=uint8_t(ss&255);
                dmas_.push_back(d);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        write_memory(addr,data,len);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    } else {
        if (addr==CONTROL+0x100 && len>=48) {
            unsigned char out[48]={0};
            put_u32(out, status_); put_u32(out+4,total_cycles_);
            put_u32(out+8,counts_[0]); put_u32(out+12,counts_[1]); put_u32(out+16,counts_[2]);
            put_u32(out+20,crcs_[0]); put_u32(out+24,crcs_[1]); put_u32(out+28,crcs_[2]);
            put_u32(out+32,uint32_t(checkpoints_.size()));
            std::memcpy(data,out,48);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr>=CONTROL+0x1000 && len>=16) {
            uint32_t n=(addr-CONTROL-0x1000)/16;
            unsigned char out[16]={0};
            if (n<checkpoints_.size()) { auto& c=checkpoints_[n]; put_u32(out,c.eng); put_u32(out+4,c.idx); put_u32(out+8,c.delta); put_u32(out+12,c.crc); }
            std::memcpy(data,out,16);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        read_memory(addr,data,len);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    }
}
