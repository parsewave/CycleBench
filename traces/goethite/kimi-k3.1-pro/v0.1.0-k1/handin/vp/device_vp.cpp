#include "device_vp.h"
#include "model_internal.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace {
constexpr uint32_t control=0x10000000u;
uint32_t word_at(const unsigned char* p) {
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
void put_word(unsigned char* p,uint32_t v) {
    for (unsigned i=0;i<4;++i) p[i]=static_cast<unsigned char>(v>>(8*i));
}
struct StreamDecoder {
    const std::vector<unsigned char>& mem;
    uint32_t base;
    uint64_t bit=0;
    uint32_t run=0;
    std::array<int,16>& palette;
    uint32_t get(unsigned n) {
        uint32_t v=0;
        for (unsigned i=0;i<n;++i,++bit) v|=((mem[base+(bit>>3)]>>(bit&7))&1u)<<i;
        return v;
    }
    uint32_t next() {
        if (run) { --run; return 0; }
        for (;;) {
            uint32_t tag=get(2);
            if (tag==0) {
                uint32_t v=0;
                for (unsigned lane=0;lane<4;++lane) v|=get(8)<<(8*lane);
                return v;
            }
            if (tag==1) { uint32_t n=get(4)+1; run=n-1; return 0; }
            if (tag==2) {
                if (get(1)) {
                    uint32_t p=get(4);
                    for (unsigned j=0;j<4;++j) palette[(p+j)&15]=static_cast<int8_t>(get(8));
                } else {
                    uint32_t v=0;
                    for (unsigned lane=0;lane<4;++lane) v|=uint32_t(uint8_t(palette[get(4)]))<<(8*lane);
                    return v;
                }
            } else {
                uint32_t mask=get(4),v=0;
                for (unsigned lane=0;lane<4;++lane) if (mask&(1u<<lane)) v|=get(8)<<(8*lane);
                return v;
            }
        }
    }
};
}

struct ModelState {
    std::vector<unsigned char> mem=std::vector<unsigned char>(1u<<24);
    std::vector<TileDesc> tiles;
    std::vector<DmaDesc> dmas;
    std::array<std::array<int,16>,2> palettes{};
    uint32_t limit=2000000;
    uint32_t total=1, status=1;
    std::array<uint32_t,3> counts{};
    std::array<uint32_t,3> crcs{};
    std::vector<Checkpoint> checkpoints;
    std::array<std::vector<Retire>,3> records;
    ModelState() { reset(); }
    void reset() {
        tiles.clear(); dmas.clear(); checkpoints.clear();
        for (auto& r:records) r.clear();
        counts={}; crcs={}; total=1; status=1;
        for (auto& p:palettes) p={0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};
    }
    uint32_t read32(uint32_t a) const { return word_at(mem.data()+a); }
    uint16_t read16(uint32_t a) const { return uint16_t(mem[a])|(uint16_t(mem[a+1])<<8); }
    uint32_t post(uint32_t value,const TileDesc& d) const {
        if (!d.post) return value;
        int32_t s=static_cast<int32_t>(value+uint32_t((d.group^0x15u)-32u));
        if (s<0) return 0;
        uint32_t v=static_cast<uint32_t>(s)>>2;
        if (d.post==2 && v>255) v=255;
        return v;
    }
    void execute() {
        std::array<std::vector<uint32_t>,3> values,taps,desc_ids;
        std::vector<std::vector<TapTiming>> traces(tiles.size());
        for (size_t di=0;di<tiles.size();++di) {
            const TileDesc& d=tiles[di];
            uint32_t vectors=d.reuse?d.k:d.h*d.w*d.k;
            std::vector<uint32_t> weights;
            weights.reserve(vectors);
            if (d.comp) {
                StreamDecoder dec{mem,d.wt,0,0,palettes[d.eng]};
                for (uint32_t j=0;j<vectors;++j) weights.push_back(dec.next());
            } else {
                for (uint32_t j=0;j<vectors;++j) weights.push_back(read32(d.wt+4*j));
            }
            for (uint32_t p=0;p<d.h*d.w;++p) {
                uint32_t r=p/d.w,c=p%d.w,acc=0;
                for (uint32_t t=0;t<d.k;++t) {
                    uint32_t j=p*d.k+t;
                    uint32_t av=0;
                    if (!d.gather) av=read32(d.act+4*(r*d.act_stride+c*d.k+t));
                    else {
                        uint16_t index=read16(d.idx+2*j);
                        if (index!=0xffffu) av=read32(d.act+4*(r*d.act_stride+(index&0xfff)));
                    }
                    uint32_t wv=weights[d.reuse?t:j];
                    TapTiming trace;
                    trace.act_line=d.gather && read16(d.idx+2*j)==0xffffu ? 0xffffffffu : ((d.gather ? d.act+4*(r*d.act_stride+(read16(d.idx+2*j)&0xfff)) : d.act+4*(r*d.act_stride+c*d.k+t))>>5);
                    trace.wt_line=(d.wt+4*(d.reuse?t:j))>>5;
                    trace.wt_zero=wv==0;
                    for (unsigned lane=0;lane<4;++lane) {
                        int a=static_cast<int8_t>(av>>(8*lane));
                        int w=static_cast<int8_t>(wv>>(8*lane));
                        acc+=uint32_t(int32_t(a*w));
                        if (a && w) ++trace.active;
                    }
                    traces[di].push_back(trace);
                }
                uint32_t v=post(acc,d);
                put_word(mem.data()+d.out+4*p*d.out_stride,v);
                values[d.eng].push_back(v); taps[d.eng].push_back(d.k); desc_ids[d.eng].push_back(di);
            }
        }
        for (size_t di=0;di<dmas.size();++di) {
            const DmaDesc& d=dmas[di];
            for (uint32_t r=0;r<d.rows;++r) for (uint32_t l=0;l<d.lines;++l) {
                uint32_t src=d.src+32*(r*d.src_stride+l),dst=d.dst+32*(r*d.dst_stride+l);
                for (unsigned b=0;b<32;++b) {
                    unsigned char v=mem[src+b]; mem[dst+b]=v;
                    values[2].push_back(v);
                }
                for (unsigned q=0;q<8;++q) {
                    taps[2].push_back(1); desc_ids[2].push_back(di);
                }
            }
        }
        std::array<std::vector<uint32_t>,3> packed_values;
        std::array<std::vector<uint32_t>,3> packed_taps,packed_desc;
        for (unsigned e=0;e<2;++e) { packed_values[e]=std::move(values[e]); packed_taps[e]=std::move(taps[e]); packed_desc[e]=std::move(desc_ids[e]); }
        for (size_t i=0;i<values[2].size();i+=32) {
            uint32_t line_values[8]{};
            for (unsigned b=0;b<32;++b) line_values[b/4]|=values[2][i+b]<<(8*(b%4));
            for (unsigned q=0;q<8;++q) { packed_values[2].push_back(line_values[q]); packed_taps[2].push_back(1); packed_desc[2].push_back(desc_ids[2][i]); }
        }
        TimingResult timing=schedule_device(tiles,dmas,traces,packed_values,packed_taps,packed_desc);
        records=std::move(timing.records);
        std::array<uint32_t,3> next{1,1,1},last{},committed{},crc_state{};
        std::vector<std::pair<uint64_t,unsigned>> order;
        for (unsigned e=0;e<3;++e) {
            uint32_t count=0;
            for (auto& r:records[e]) {
                count+=r.taps;
                if (count>=128*next[e] && r.time<=limit) {
                    Checkpoint cp{e,next[e]++,static_cast<uint32_t>(r.time-last[e]),r.crc,r.time};
                    last[e]=r.time; checkpoints.push_back(cp);
                }
                if (r.time<=limit) { committed[e]=count; crc_state[e]=r.crc; }
            }
        }
        std::sort(checkpoints.begin(),checkpoints.end(),[](const Checkpoint& a,const Checkpoint& b){ return a.absolute!=b.absolute?a.absolute<b.absolute:a.eng<b.eng; });
        total=timing.total<=limit?static_cast<uint32_t>(timing.total):limit;
        status=timing.total<=limit?1:2;
        if (status!=1) counts=committed;
        if (status==1) {
            for (unsigned e=0;e<2;++e) { counts[e]=0; for (uint32_t t:packed_taps[e]) counts[e]+=t; }
            counts[2]=static_cast<uint32_t>(packed_taps[2].size());
            crcs=timing.final_crc;
        } else crcs=crc_state;
        checkpoints.erase(std::remove_if(checkpoints.begin(),checkpoints.end(),[&](const Checkpoint& cp){return cp.absolute>total;}),checkpoints.end());
    }
    void read_result(unsigned char* p) {
        put_word(p,status); put_word(p+4,total);
        for (unsigned e=0;e<3;++e) { put_word(p+8+4*e,counts[e]); put_word(p+20+4*e,crcs[e]); }
        put_word(p+32,static_cast<uint32_t>(checkpoints.size()));
        put_word(p+36,0); put_word(p+40,0); put_word(p+44,0);
    }
};

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_module(name),state_(new ModelState) {
    target_sock.register_b_transport(this,&DeviceVp::transport);
}
DeviceVp::~DeviceVp()=default;
void DeviceVp::transport(tlm::tlm_generic_payload& tx,sc_core::sc_time& delay) {
    uint64_t a=tx.get_address(); unsigned n=tx.get_data_length();
    unsigned char* p=tx.get_data_ptr();
    bool ok=p && ((a<=0xffffffu && n<=0x1000000u-a) || (a>=control && a+n<=control+0x2000));
    if (ok && tx.get_command()==tlm::TLM_WRITE_COMMAND) {
        if (a<=0xffffffu) std::memcpy(state_->mem.data()+a,p,n);
        else if (a==control && n==4) {
            uint32_t v=word_at(p);
            if (v&2) state_->reset();
            if (v&1) { state_->execute(); delay=sc_core::sc_time(state_->total,sc_core::SC_NS); }
        } else if (a==control+4 && n==4) state_->limit=word_at(p)?word_at(p):2000000;
        else if ((a==control+0x20 || a==control+0x40) && n==32) {
            TileDesc d; d.eng=(a-(control+0x20))/32;
            d.act=word_at(p); d.wt=word_at(p+4); d.idx=word_at(p+8); d.out=word_at(p+12);
            uint32_t shape=word_at(p+16),strides=word_at(p+20),flags=word_at(p+24);
            d.h=shape>>24; d.w=(shape>>16)&255; d.k=(shape>>8)&255; d.group=shape&255;
            d.act_stride=strides&0xffff; d.out_stride=strides>>16;
            d.comp=flags&1; d.gather=flags&2; d.reuse=flags&4; d.bypass=flags&8; d.direct=flags&16; d.post=(flags>>5)&3;
            state_->tiles.push_back(d);
        } else if (a==control+0x60 && n==20) {
            DmaDesc d; d.src=word_at(p); d.dst=word_at(p+4);
            uint32_t lr=word_at(p+8),ss=word_at(p+12);
            d.lines=lr&0xffff; d.rows=lr>>16; d.src_stride=ss&0xffff; d.dst_stride=ss>>16;
            state_->dmas.push_back(d);
        } else ok=false;
    } else if (ok && tx.get_command()==tlm::TLM_READ_COMMAND) {
        if (a==control+0x100 && n==48) state_->read_result(p);
        else if (a>=control+0x1000 && a+16<=control+0x1000+16*state_->checkpoints.size() && n==16) {
            const Checkpoint& cp=state_->checkpoints[(a-control-0x1000)/16];
            put_word(p,cp.eng); put_word(p+4,cp.idx); put_word(p+8,cp.delta); put_word(p+12,cp.crc);
        } else ok=false;
    } else ok=false;
    tx.set_response_status(ok?tlm::TLM_OK_RESPONSE:tlm::TLM_COMMAND_ERROR_RESPONSE);
}
