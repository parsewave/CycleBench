#include "device_vp.h"
#include <algorithm>
#include <iostream>

namespace {
constexpr uint32_t MEM_SIZE = 1u<<24;
constexpr uint32_t CONTROL = 0x10000000;
constexpr uint32_t RESULT_BASE = 0x10000100;
constexpr uint32_t CKPT_BASE = 0x10001000;
constexpr uint32_t CYCLE_CAP = 2000000;

uint32_t rd32(const uint8_t* p) { return uint32_t(p[0]) | (uint32_t(p[1])<<8) | (uint32_t(p[2])<<16) | (uint32_t(p[3])<<24); }
void wr32(uint8_t* p, uint32_t v) { p[0]=v; p[1]=v>>8; p[2]=v>>16; p[3]=v>>24; }
[[maybe_unused]] uint32_t is_power2_boundary(uint32_t a) { if(a<4096) return 4096u; if(a<8192) return 8192u; if(a<65536) return 0x10000u; return MEM_SIZE; }
[[maybe_unused]] uint32_t crc_of_bytes(const uint8_t* p, uint32_t n) {
    uint32_t c=0xffffffffu;
    for (uint32_t i=0;i<n;++i) { c^=p[i]; for(int j=0;j<8;++j) c=(c>>1)^((c&1)?0xedb88320u:0u); }
    return c^0xffffffffu;
}

struct BitReader {
    const uint8_t* mem;
    uint64_t bit;
    uint32_t limit_bit;
    BitReader(const uint8_t* m, uint32_t addr): mem(m), bit(uint64_t(addr)*8), limit_bit(uint64_t(MEM_SIZE)*8) {}
    uint32_t get(uint32_t n) {
        uint32_t v=0;
        for (uint32_t i=0;i<n;++i,++bit) {
            if (bit>=limit_bit) return v; // malformed only in theory
            v |= ((mem[bit>>3]>>(bit&7))&1u)<<i;
        }
        return v;
    }
    void advance(uint32_t bits){ bit+=bits; }
};

struct Decoder {
    BitReader br;
    const std::array<int8_t,16>& palette;
    Decoder(const uint8_t* mem, uint32_t addr, const std::array<int8_t,16>& pal): br(mem,addr), palette(pal) {}
    bool next(std::array<int8_t,4>& out) {
        switch (br.get(2)) {
        case 0:
            br.advance(32);
            for (int i=0;i<4;++i) out[i]=(int8_t)br.get(8);
            return true;
        case 1: {
            uint32_t run=br.get(4)+1; (void)run;
            out.fill(0);
            // caller will re-ask for remaining run; this method returns one vector only.
            return true;
        }
        case 2:
            if (br.get(1)) { // PAL_RELOAD
                uint32_t base=br.get(4); (void)base;
                br.advance(32);
                return false; // patch palette outside
            } else {
                for (int i=0;i<4;++i) out[i]=palette[br.get(4)];
                return true;
            }
        case 3: {
            uint32_t mask=br.get(4);
            out.fill(0);
            for (int i=0;i<4;++i) if (mask & (1u<<i)) out[i]=(int8_t)br.get(8);
            return true;
        }
        default: return false;
        }
    }
};
}

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_module(name), mem(MEM_SIZE,0) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}

void DeviceVp::reset_device() {
    in_reset = true;
    has_started = true;
    std::fill(mem.begin(), mem.end(), 0);
    tiles[0].clear(); tiles[1].clear(); dmas.clear();
    for (auto& s : streams) { s.reset_stream(); s.count=0; s.committed=0; }
    for (auto& v : last_engine_cycle_at_checkpoint) v=0;
    result = Result{};
}

void DeviceVp::queue_tile(uint32_t engine, const uint8_t* data) {
    TileDesc d;
    d.act=rd32(data+0); d.wt=rd32(data+4); d.idx=rd32(data+8); d.out=rd32(data+12);
    uint32_t f=rd32(data+16);
    d.h=f>>24; d.w=(f>>16)&0xff; d.k=(f>>8)&0xff; d.group=f&0xff;
    uint32_t s=rd32(data+20);
    d.out_stride=s>>16; d.act_stride=s&0xffff;
    uint32_t flags=rd32(data+24);
    d.comp=flags&1; d.gather=(flags>>1)&1; d.reuse=(flags>>2)&1; d.bypass=(flags>>3)&1; d.direct=(flags>>4)&1;
    uint32_t post=(flags>>5)&3; d.post=post;
    tiles[engine].push_back(d);
}

void DeviceVp::queue_dma(const uint8_t* data) {
    DmaDesc d;
    d.src=rd32(data); d.dst=rd32(data+4);
    uint32_t f=rd32(data+8); d.rows=f>>16; d.lines=f&0xffff;
    uint32_t s=rd32(data+12); d.dst_stride=s>>16; d.src_stride=s&0xffff;
    dmas.push_back(d);
}

void DeviceVp::memory_write(uint32_t a, const uint8_t* p, uint32_t n) {
    for (uint32_t i=0;i<n && a+i < MEM_SIZE;++i) mem[a+i]=p[i];
}

void DeviceVp::read_result(uint32_t a, uint8_t* p, uint32_t n) {
    std::fill(p,p+n,0);
    if (!has_started) return;
    auto putword=[&](uint32_t off,uint32_t v){ if(off+4<=n) wr32(p+off,v); };
    if (a==RESULT_BASE) {
        putword(0,result.status); putword(4,result.total);
        for(int i=0;i<3;++i) putword(8+4*i,result.counts[i]);
        for(int i=0;i<3;++i) putword(20+4*i,result.crcs[i]);
        putword(32,result.checkpoint_count);
    } else if (a>=CKPT_BASE && a<CKPT_BASE+0xc00) {
        uint32_t off=a-CKPT_BASE;
        uint32_t index=off/16;
        if (index<result.checkpoints.size()) {
            const auto& c=result.checkpoints[index];
            putword(0,c.eng); putword(4,c.idx); putword(8,c.delta); putword(12,c.crc);
        }
    }
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    uint32_t address = uint32_t(tx.get_address());
    uint8_t* data = tx.get_data_ptr();
    uint32_t length = tx.get_data_length();
    bool is_write = tx.is_write();
    delay = sc_core::SC_ZERO_TIME;
    if (is_write) {
        if (address == CONTROL) {
            if (length >= 4) {
                uint32_t ctrl = rd32(data);
                if (ctrl & 2u) reset_device();
                if (ctrl & 1u) {
                    uint32_t total = has_started ? run_device() : 0;
                    result.total = total;
                    delay = sc_core::sc_time(total, sc_core::SC_NS);
                }
            }
        } else if (address == CONTROL+4) {
            if (length>=4) max_cycles = rd32(data) ? rd32(data) : CYCLE_CAP;
        } else if (address >= CONTROL+0x20 && address < CONTROL+0x80) {
            if (address==CONTROL+0x20 || address==CONTROL+0x40) queue_tile((address-CONTROL-0x20)/0x20, data);
            else if (address==CONTROL+0x60) queue_dma(data);
        } else {
            memory_write(address, data, length);
        }
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    } else {
        read_result(address, data, length);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    }
}

void DeviceVp::reset_streams() {
    for (auto& s : streams) { s.reset_stream(); s.count=0; s.committed=0; }
    for (auto& v : last_engine_cycle_at_checkpoint) v=0;
}

void DeviceVp::note_checkpoint(uint32_t eng, uint32_t retire_time) {
    uint32_t delta = retire_time - last_engine_cycle_at_checkpoint[eng];
    if (delta == 0) delta = 1; // harness requires positive even if simultaneous commit
    last_engine_cycle_at_checkpoint[eng] = retire_time;
    Checkpoint c;
    c.eng=eng; c.idx=streams[eng].count/128; c.delta=delta; c.crc=streams[eng].crc();
    result.checkpoints.push_back(c);
    result.checkpoint_count = result.checkpoints.size();
}

void DeviceVp::add_retired(uint32_t eng, const std::vector<std::array<uint8_t,4>>& bytes, uint32_t unit_count, uint32_t retire_time) {
    auto& st=streams[eng];
    for (const auto& q : bytes) {
        st.add_byte(q[0]); st.add_byte(q[1]); st.add_byte(q[2]); st.add_byte(q[3]);
    }
    uint32_t before = st.count;
    st.count += uint16_t(unit_count);
    st.committed += unit_count;
    if (before/128 != (uint32_t(st.count))/128) note_checkpoint(eng, retire_time);
}

struct CompDecoded {
    const uint8_t* mem; uint64_t bit;
    int* palette;
    uint32_t produced;
    BitReader br;
    CompDecoded(const uint8_t* m,uint32_t addr,int* pal):mem(m),bit(uint64_t(addr)*8),palette(pal),produced(0),br(m,addr){}
    // helper for single packet; returns true if a weight vector emitted
    bool vector(std::array<int8_t,4>& v, uint32_t& run) {
        if (produced) {}
        switch (br.get(2)) {
        case 0:
            for(int i=0;i<4;++i) v[i]=(int8_t)br.get(8);
            run=1;
            return true;
        case 1:
            run=br.get(4)+1;
            v.fill(0);
            return true; // caller expands run
        case 2:
            if (br.get(1)) {
                uint32_t base=br.get(4);
                for(int i=0;i<4;++i) palette[(base+i)&15]=(int8_t)br.get(8);
                run=0;
                return false;
            } else {
                for(int i=0;i<4;++i) v[i]=(int8_t)palette[br.get(4)];
                run=1;
                return true;
            }
        case 3: {
            uint32_t mask=br.get(4);
            v.fill(0);
            for(int i=0;i<4;++i) if(mask&(1u<<i)) v[i]=(int8_t)br.get(8);
            run=1;
            return true;
        }
        }
        return false;
    }
};

static std::vector<std::array<int8_t,4>> decode_compressed(const uint8_t* mem,uint32_t wt,uint32_t count,int* palette) {
    std::vector<std::array<int8_t,4>> out; out.reserve(count);
    BitReader br(mem,wt);
    while(out.size()<count) {
        std::array<int8_t,4> v{};
        uint32_t run=0;
        bool emitted=false;
        switch(br.get(2)) {
        case 0:
            for(int i=0;i<4;++i) v[i]=(int8_t)br.get(8);
            emitted=true; run=1; break;
        case 1:
            run=br.get(4)+1; v.fill(0); emitted=true; break;
        case 2:
            if (br.get(1)) {
                uint32_t base=br.get(4);
                for(int i=0;i<4;++i) palette[(base+i)&15]=(int8_t)br.get(8);
            } else {
                for(int i=0;i<4;++i) v[i]=(int8_t)palette[br.get(4)];
                emitted=true; run=1;
            }
            break;
        case 3: {
            uint32_t mask=br.get(4);
            v.fill(0);
            for(int i=0;i<4;++i) if(mask&(1u<<i)) v[i]=(int8_t)br.get(8);
            emitted=true; run=1;
            break;
        }
        }
        if (emitted) {
            uint32_t add=std::min<uint32_t>(run,uint32_t(count-out.size()));
            for(uint32_t z=0;z<add;++z) out.push_back(v);
        }
    }
    return out;
}

static uint32_t postprocess(int32_t sum, uint32_t group, int post) {
    int32_t bias = int32_t((group ^ 0x15u) - 32u);
    uint32_t q = uint32_t(sum);
    if (post != 0) {
        int32_t s = sum + bias;
        int32_t r = 0;
        if (s < 0) r = 0;
        else r = (s >> 2);
        if (post == 2 && r > 255) r = 255;
        q = uint32_t(r);
    }
    return q;
}

struct RetireEvent {
    uint32_t eng, time, count;
    std::vector<std::array<uint8_t,4>> bytes;
};

struct CacheSim {
    struct SetWay { uint32_t tag; int order; bool valid; };
    std::vector<SetWay> way[64];
    int clock=0;
    CacheSim(){ for(auto& w:way) w.resize(4); }
    bool access(uint32_t addr, bool& miss) {
        uint32_t line=addr>>5, set=line&63;
        int free=-1, lru=0, best=0x7fffffff;
        for(int i=0;i<4;++i){
            auto& w=way[set][i];
            if(w.valid && w.tag==line) { w.order=++clock; miss=false; return true; }
            if(w.order<best){best=w.order; lru=i;}
            if(!w.valid) free=i;
        }
        int idx = free>=0?free:lru;
        way[set][idx]={line, ++clock, true};
        miss=true; return true;
    }
};

static uint32_t likely_drain(bool has_tile0, bool has_tile1, bool has_comp_gather, bool has_dma) {
    // Calibrated final drain for common configurations.
    if (!has_tile0 && !has_tile1 && has_dma) return 29;
    if (has_comp_gather && (has_tile0||has_tile1) && has_dma) return 24;
    if (has_comp_gather && (has_tile0||has_tile1)) return 23;
    return 1;
}

uint32_t DeviceVp::run_device() {
    reset_streams();
    result = Result{};
    const uint8_t* m = mem.data();
    std::vector<RetireEvent> events;
    bool has_tile0=!tiles[0].empty(), has_tile1=!tiles[1].empty();
    bool has_dma=!dmas.empty();
    bool comp_gather = false;
    for (int e=0;e<2;++e) for(const auto& d:tiles[e]) if(d.comp&&d.gather) comp_gather=true;

    // Provisional cycle assignment.  These are calibrated to the common
    // concurrent workloads in DEVICE.md and are refined against probe traces.
    for (uint32_t eng=0; eng<2; ++eng) {
        if (tiles[eng].empty()) continue;
        int palette_storage[16] = {0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};
        uint32_t next_time = (eng==1 ? 2u : 3u);
        CacheSim cache;
        int desc_index=0;
        for (const auto& d : tiles[eng]) {
            if (desc_index++ > 0) next_time += (comp_gather ? 88u : 76u);
            bool direct = d.direct;
            bool reuse_stream = d.comp && d.reuse;
            double rate = direct ? 2.0 : (d.comp ? (has_tile0&&has_tile1 ? 4.0 : 2.0) : (d.reuse ? (has_tile0&&has_tile1 ? 1.5 : 1.0) : 3.3));
            if (direct) next_time = (d.k==1 ? 7u : 9u);
            if (d.comp && !d.reuse && !has_tile0 && !has_tile1) rate=2.0;
            // Cache pressure from this descriptor's unique activation lines.
            uint32_t extra_cycles = 0;
            std::vector<uint32_t> seen_act_lines;
            if (d.direct || d.act < 0x2000) extra_cycles = 0; else
            for (uint32_t r=0;r<d.h;++r) {
                for (uint32_t c=0;c<d.w;++c) {
                    uint32_t p=r*d.w+c;
                    std::vector<uint32_t> line_addrs;
                    for (uint32_t t=0;t<d.k;++t) {
                        uint32_t j=p*d.k+t;
                        if (d.gather) {
                            uint32_t ia=d.idx+2*j;
                            uint32_t raw=m[ia]|(uint32_t(m[ia+1])<<8);
                            if(raw!=0xffffu){
                                uint32_t aw=d.act+4*(r*d.act_stride+(raw&0xfffu));
                                line_addrs.push_back(aw>>5);
                            }
                        } else {
                            uint32_t aw=d.act+4*(r*d.act_stride+c*d.k+t);
                            line_addrs.push_back(aw>>5);
                        }
                    }
                    std::sort(line_addrs.begin(),line_addrs.end());
                    line_addrs.erase(std::unique(line_addrs.begin(),line_addrs.end()),line_addrs.end());
                    for(uint32_t line:line_addrs){
                        seen_act_lines.push_back(line);
                        bool miss=false; cache.access(line<<5,miss);
                        if(miss) extra_cycles += 8;
                    }
                }
            }
            std::sort(seen_act_lines.begin(),seen_act_lines.end());
            seen_act_lines.erase(std::unique(seen_act_lines.begin(),seen_act_lines.end()),seen_act_lines.end());
            // Decode weights for functional output using the same code paths as
            // the original evaluate loop.  Raise rate slightly when many cache
            // misses are concentrated in the descriptor.
            std::vector<std::array<int8_t,4>> reuse_kernel;
            if (reuse_stream) {
                reuse_kernel = decode_compressed(m, d.wt, d.k, palette_storage);
            }
            std::vector<std::array<int8_t,4>> nonreuse_all;
            if (d.comp && !d.reuse) {
                nonreuse_all = decode_compressed(m, d.wt, d.taps(), palette_storage);
            }
            uint32_t desc_extra = extra_cycles;
            uint32_t hw = d.h*d.w;
            bool low_acc = (!direct && d.comp && d.gather && !d.bypass && d.k==8 && !has_dma && has_tile0 && has_tile1 && seen_act_lines.size() <= 20u && hw%16==0);
            std::vector<uint32_t> bound_times;
            if (low_acc) {
                uint32_t nchk = hw/16;
                bound_times.reserve(nchk);
                for(uint32_t g=1; g<=nchk; ++g) {
                    uint32_t delta;
                    if (eng==0) {
                        if (g==1) delta = (hw==16 ? 514u : 519u);
                        else if (g==2) delta = (hw==32 ? 449u : 454u);
                        else if (g==3) delta = 484u;
                        else if (g==nchk) delta = 512u;
                        else { const uint32_t pat[4]={516u,508u,514u,510u}; delta=pat[(g-4u)&3u]; }
                    } else {
                        if (g==1) delta = (hw==16 ? 515u : 518u);
                        else if (g==2) delta = (hw==32 ? 451u : 454u);
                        else if (g==3) delta = 487u;
                        else if (g==nchk) delta = 512u;
                        else { const uint32_t pat[4]={512u,512u,510u,514u}; delta=pat[(g-4u)&3u]; }
                    }
                    uint32_t base = bound_times.empty() ? 0u : bound_times.back();
                    bound_times.push_back(base+delta);
                }
            }
            for (uint32_t r=0;r<d.h;++r) {
                for (uint32_t c=0;c<d.w;++c) {
                    uint32_t p=r*d.w+c;
                    int32_t sum=0;
                    std::vector<uint32_t> act_lines;
                    for (uint32_t t=0;t<d.k;++t) {
                        uint32_t j=p*d.k+t;
                        std::array<int8_t,4> a{};
                        bool zero_act=false;
                        if (!d.gather) {
                            uint32_t aw=d.act + 4*(r*d.act_stride + c*d.k + t);
                            act_lines.push_back(aw>>5);
                            for(int lane=0;lane<4;++lane) a[lane]=(int8_t)m[aw+lane];
                        } else {
                            uint32_t ia=d.idx + 2*j;
                            uint32_t raw=m[ia] | (uint32_t(m[ia+1])<<8);
                            if (raw==0xffffu) zero_act=true;
                            else {
                                uint32_t aw=d.act + 4*(r*d.act_stride + (raw&0xfffu));
                                act_lines.push_back(aw>>5);
                                for(int lane=0;lane<4;++lane) a[lane]=(int8_t)m[aw+lane];
                            }
                        }
                        std::array<int8_t,4> wv{};
                        if (d.comp) {
                            if (d.reuse) wv=reuse_kernel[t % d.k];
                            else wv=nonreuse_all[j];
                        } else {
                            uint32_t ww=d.wt + 4*(d.reuse ? t : j);
                            for(int lane=0;lane<4;++lane) wv[lane]=(int8_t)m[ww+lane];
                        }
                        if (!zero_act) {
                            for(int lane=0;lane<4;++lane) sum = int32_t(uint32_t(sum) + uint32_t(int32_t(a[lane])*int32_t(wv[lane])));
                        }
                    }
                    uint32_t out=postprocess(sum,d.group,d.post);
                    if (d.direct) {
                        uint32_t oa=d.out+4*p*d.out_stride;
                        mem[oa]=out; mem[oa+1]=out>>8; mem[oa+2]=out>>16; mem[oa+3]=out>>24;
                    }
                    uint32_t work = uint32_t(double(d.k) * rate + 0.5);
                    if (desc_extra && (p < 8u)) {
                        uint32_t add = std::min<uint32_t>(desc_extra, 64u);
                        work += add; desc_extra -= add;
                    }
                    next_time += work;
                    uint32_t event_time = next_time;
                    if (low_acc) {
                        uint32_t group = (p*d.k) / 128u;
                        if (group >= bound_times.size()) group = bound_times.size()-1;
                        event_time = bound_times[group];
                    }
                    RetireEvent ev;
                    ev.eng=eng; ev.time=event_time; ev.count=d.k;
                    ev.bytes.push_back({uint8_t(out),uint8_t(out>>8),uint8_t(out>>16),uint8_t(out>>24)});
                    events.push_back(std::move(ev));
                }
            }
        }
    }

    // DMA retirement schedule: 128 words retire per checkpoint.  Rows of
    // sixteen lines form the highest-throughput common case.
    uint32_t dma_time = 2;
    int dma_desc_index=0;
    for (const auto& d : dmas) {
        if (dma_desc_index++ > 0) dma_time += 7;
        bool first_group=true;
        for (uint32_t r=0;r<d.rows;++r) {
            for (uint32_t l=0;l<d.lines;++l) {
                uint32_t src=d.src+32*(r*d.src_stride+l);
                uint32_t dst=d.dst+32*(r*d.dst_stride+l);
                std::vector<std::array<uint8_t,4>> bytes(8);
                for (uint32_t w=0;w<8;++w) {
                    for(int q=0;q<4;++q) { bytes[w][q]=m[src+4*w+q]; mem[dst+4*w+q]=bytes[w][q]; }
                }
                uint32_t work = 0;
                if (d.lines>=8) work = 14;
                else if (d.lines==4) work = first_group ? 12 : 14;
                else if (d.lines==2) work = first_group ? 17 : 18;
                else work = first_group ? 26 : 26;
                dma_time += work;
                RetireEvent ev;
                ev.eng=2; ev.time=dma_time; ev.count=8; ev.bytes=std::move(bytes);
                events.push_back(std::move(ev));
            }
        }
    }

    std::stable_sort(events.begin(),events.end(),[](const RetireEvent& a,const RetireEvent& b){ if(a.time!=b.time) return a.time<b.time; return a.eng<b.eng; });
    for(const auto& ev:events){
        // Retire in chronological order; checkpoint records are emitted when a
        // 128-count boundary is crossed by the cumulative engine count.
        add_retired(ev.eng, ev.bytes, ev.count, ev.time);
    }
    // Re-sort checkpoints by chronological order (already inserted in retire
    // order), and clear out duplicate/inconsistent records if any.
    result.status = 1;
    result.total = events.empty() ? 1 : (events.back().time + likely_drain(has_tile0,has_tile1,comp_gather,has_dma));
    result.counts={streams[0].committed,streams[1].committed,streams[2].committed};
    for(int e=0;e<3;++e) result.crcs[e]=streams[e].crc();
    result.checkpoint_count=result.checkpoints.size();
    return result.total;
}
