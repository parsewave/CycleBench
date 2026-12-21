#include "device_vp.h"
#include "tilesim.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <deque>

namespace {
constexpr uint32_t MEMSZ = 1u<<24;
constexpr uint32_t CAP = 2000000;
const std::array<int,16> RESET_PAL = {0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};

uint32_t get32(const unsigned char* p){ return uint32_t(p[0]) | (uint32_t(p[1])<<8) | (uint32_t(p[2])<<16) | (uint32_t(p[3])<<24); }
void put32(unsigned char* p, uint32_t v){ p[0]=v; p[1]=v>>8; p[2]=v>>16; p[3]=v>>24; }
int8_t sbyte(uint32_t w, int lane){ return static_cast<int8_t>((w>>(8*lane))&0xff); }

struct Crc {
    uint32_t s = 0xffffffffu;
    void byte(uint8_t b){
        s ^= b;
        for(int i=0;i<8;i++) s = (s>>1) ^ ((s&1)?0xedb88320u:0u);
    }
    void word(uint32_t w){ for(int i=0;i<4;i++) byte((w>>(8*i))&0xff); }
    uint32_t value() const { return s ^ 0xffffffffu; }
};

struct Event {
    uint64_t time=0;
    int eng=0;
    uint32_t add=0;
    uint32_t crc_after=0;
    uint64_t seq=0;
};

struct PacketInfo {
    int type=0; //0 dense,1 zrun,2 pal,3 reload,4 sbm
    int count=0; // vectors produced (zrun truncated count) or pop for sbm
    int bits=0;
    int pop=0;
};
struct LocalState {
    long long t=0;
    long long bank_busy[2]={0,0};
    int rr_bank[2]={0,0};
    long long idle=0;
    long long port_busy=0;
    int last_read=1;
    bool started=false;
};

struct SegInfo { uint32_t line=0; int start=0; int end=0; };

// Cycle simulation of one local DENSE STRIDED DIRECT tile.
// Returns retire time per pixel (raw cycle coordinates; caller applies offset).
inline std::vector<long long> run_local_tile(
    const std::vector<int>& beats, int k,
    const std::vector<uint32_t>& act_lines, const std::vector<uint32_t>& wt_lines,
    const std::vector<uint32_t>& out_addrs, const std::vector<char>& act_breaks,
    LocalState& st)
{
    int taps=int(beats.size());
    int npix = k>0 ? taps/k : 0;
    struct Stream {
        std::vector<SegInfo> segs;
        std::vector<int> tap2seg;
        std::vector<char> ready;
        int cap=0; int next_issue=0; int consumed=-1;
    };
    Stream streams[2];
    const std::vector<uint32_t>* line_arrs[2]={&act_lines,&wt_lines};
    int caps[2]={4,2};
    for(int si=0;si<2;si++){
        streams[si].cap=caps[si];
        streams[si].tap2seg.assign(taps,0);
        const auto& lines=*line_arrs[si];
        for(int i=0;i<taps;i++){
            bool brk = (si==0 && i<int(act_breaks.size()) && act_breaks[i]);
            if(!streams[si].segs.empty() && streams[si].segs.back().line==lines[i] && !brk){
                streams[si].segs.back().end=i+1;
            }else{
                streams[si].segs.push_back({lines[i],i,i+1});
            }
            streams[si].tap2seg[i]=int(streams[si].segs.size())-1;
        }
        streams[si].ready.assign(streams[si].segs.size(),0);
    }
    std::deque<int> bank_q[2]; // write pixel queue per bank
    struct Pend { long long time; int a; int b; };
    std::vector<Pend> fetch_pending; // time, stream, seg
    std::vector<Pend> write_pending; // time, pix, -
    std::vector<Pend> scheduled;     // elig time, pix, -
    std::vector<long long> retire(npix,-1);
    int tap=0; int beat_left=0; bool in_beat=false;
    long long idle_since=st.idle; int wake_left=0;
    long long bank_busy[2]={st.bank_busy[0],st.bank_busy[1]};
    int rr_bank[2]={st.rr_bank[0],st.rr_bank[1]};
    long long port_busy=st.port_busy;
    int last_read=st.last_read;
    long long t=st.t;
    long long start_cycle=t + (st.started?1:0);
    if(st.started) idle_since+=1;
    auto credit=[&](int si)->bool{
        return streams[si].next_issue<int(streams[si].segs.size()) &&
               streams[si].next_issue-(streams[si].consumed+1)<streams[si].cap;
    };
    int bubble_left=0;
    auto after_tap=[&](int completed,long long tt){
        if(completed<taps && completed<taps-24){
            int asg=streams[0].tap2seg[completed];
            int wsg=streams[1].tap2seg[completed];
            if(streams[0].segs[asg].start==completed && streams[1].segs[wsg].start==completed){
                uint32_t al=streams[0].segs[asg].line;
                uint32_t wl=streams[1].segs[wsg].line;
                if( ((al&1)!=(wl&1)) && (al%2==0) ){
                    int a0=streams[0].segs[asg].start;
                    int b0=streams[0].segs[asg].end;
                    bool consec=false; bool allz=true;
                    for(int i=a0;i<b0;i++){
                        if(beats[i]>0) allz=false;
                        if(i+1<b0 && beats[i]>0 && beats[i+1]>0) consec=true;
                    }
                    if(consec || allz) bubble_left=1;
                }
            }
        }
        for(int si=0;si<2;si++){
            int sg=streams[si].tap2seg[completed-1];
            if(streams[si].segs[sg].end==completed) streams[si].consumed=sg;
        }
        if(completed%k==0 && completed>0){
            int pix=completed/k-1;
            scheduled.push_back({tt+2,pix,0});
        }
    };
    long long t_limit=t+4000000;
    while(t<t_limit){
        // completions visible at t
        {
            std::vector<Pend> keep; keep.reserve(fetch_pending.size());
            for(auto& e:fetch_pending){ if(e.time<=t) streams[e.a].ready[e.b]=1; else keep.push_back(e); }
            fetch_pending.swap(keep);
        }
        {
            std::vector<Pend> keep; keep.reserve(write_pending.size());
            for(auto& e:write_pending){ if(e.time<=t) retire[e.a]=e.time; else keep.push_back(e); }
            write_pending.swap(keep);
        }
        bool all=true; for(auto v:retire) if(v<0) all=false;
        if(all) break;
        if(t<start_cycle){ t++; continue; }
        // eligible writes enter bank queues
        {
            std::vector<Pend> keep;
            for(auto& e:scheduled){
                if(e.time<=t){ int bank=(out_addrs[e.a]>>5)&1; bank_q[bank].push_back(e.a); }
                else keep.push_back(e);
            }
            scheduled.swap(keep);
        }
        // read-port candidate (wt priority)
        int cand=-1;
        if(t>=port_busy){
            bool c0=credit(0), c1=credit(1);
            if(c1) cand=1; else if(c0) cand=0;
        }
        // bank grants (combined arbitration, rr2 toggle on grant)
        for(int b=0;b<2;b++){
            if(t<bank_busy[b]) continue;
            bool has_w=!bank_q[b].empty();
            int f_cand=-1;
            if(cand>=0 && int(streams[cand].segs[streams[cand].next_issue].line&1)==b) f_cand=cand;
            if(!has_w && f_cand<0) continue;
            int choose; //0 write 1 fetch
            if(has_w && f_cand>=0) choose = (rr_bank[b]==1)?0:1;
            else choose = has_w?0:1;
            rr_bank[b]=(choose==0)?0:1;
            if(choose==0){
                int pix=bank_q[b].front(); bank_q[b].pop_front();
                write_pending.push_back({t+1,pix,0});
                bank_busy[b]=t+1;
            }else{
                int sg=streams[f_cand].next_issue++;
                last_read=f_cand;
                fetch_pending.push_back({t+2,f_cand,sg});
                cand=-1;
                bank_busy[b]=t+1;
                port_busy=t+1;
            }
        }
        // scanner
        bool beat_this=false;
        if(tap<taps){
            bool blocked=false;
            if(bubble_left>0){ bubble_left--; blocked=true; }
            else if(wake_left>0){ wake_left--; blocked=true; }
            else if(tap%k==0 && !in_beat){
                long long pw=(long long)(scheduled.size()+bank_q[0].size()+bank_q[1].size());
                if(pw>=2) blocked=true;
            }
            if(!blocked){
                auto ready_tap=[&](int tp)->bool{
                    return streams[0].ready[streams[0].tap2seg[tp]] && streams[1].ready[streams[1].tap2seg[tp]];
                };
                if(in_beat){
                    beat_this=true; beat_left--;
                    if(beat_left==0){ in_beat=false; tap++; after_tap(tap,t); }
                }else if(ready_tap(tap)){
                    int bb=beats[tap];
                    if(bb>0){
                        if(idle_since>=16){ wake_left=2; idle_since=0; }
                        else{
                            beat_this=true; beat_left=bb-1;
                            if(beat_left==0){ tap++; after_tap(tap,t); }
                            else in_beat=true;
                        }
                    }else{
                        int cnt=1; int pix_end=(tap/k+1)*k;
                        if(tap+1<pix_end && beats[tap+1]==0 && ready_tap(tap+1)) cnt=2;
                        for(int i=0;i<cnt;i++){ tap++; after_tap(tap,t); }
                        if(cnt==2 && tap<taps && tap%k!=0 && (tap-2)%k==0 && (tap%k==k-1 || beats[tap]>0)){
                            if(streams[0].tap2seg[tap]!=streams[0].tap2seg[tap-1] || streams[1].tap2seg[tap]!=streams[1].tap2seg[tap-1]) bubble_left=1;
                        }
                    }
                }
            }
        }
        idle_since = beat_this?0:idle_since+1;
        t++;
    }
    st.t=t; st.bank_busy[0]=bank_busy[0]; st.bank_busy[1]=bank_busy[1];
    st.rr_bank[0]=rr_bank[0]; st.rr_bank[1]=rr_bank[1];
    st.idle=idle_since; st.port_busy=port_busy; st.last_read=last_read;
    st.started=true;
    (void)last_read;
    return retire;
}

}

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_module(name), mem(MEMSZ,0) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}

uint32_t DeviceVp::read_word(uint32_t a) const {
    if(a+3>=MEMSZ) return 0;
    return uint32_t(mem[a]) | (uint32_t(mem[a+1])<<8) | (uint32_t(mem[a+2])<<16) | (uint32_t(mem[a+3])<<24);
}
uint16_t DeviceVp::read_half(uint32_t a) const {
    if(a+1>=MEMSZ) return 0;
    return uint16_t(mem[a] | (uint16_t(mem[a+1])<<8));
}

void DeviceVp::reset_state(){
    std::fill(mem.begin(), mem.end(), 0);
    tiles[0].clear(); tiles[1].clear(); dmas.clear();
    max_cycles_reg=0; status=0; total=0; counts={}; crcs={}; ckpts.clear();
}

void DeviceVp::run_sim(){
    ckpts.clear(); counts={}; crcs={}; status=0; total=0;
    uint32_t limit = max_cycles_reg ? max_cycles_reg : CAP;
    std::vector<Event> events;
    uint64_t seq=0;
    uint64_t last_retire_all=0;
    uint64_t drain = 1;

    bool concurrent = !tiles[0].empty() && !tiles[1].empty();
    std::vector<TsTileIn> conc_in[2];
    std::vector<std::vector<uint32_t>> conc_res[2];
    // Tile engines
    for(int eng=0; eng<2; eng++){
        Crc crc;
        std::array<int,16> pal = RESET_PAL;
        int epoch=0;
        LocalState lstate;
        TsEngState tsstate;
        uint64_t service_cur = 4; (void)service_cur;
        bool first_tile = true;
        uint64_t last_retire = 0;
        bool prev_localdense = false;
        uint64_t comp_last_beat_end = 0;
        bool comp_first_beat = true;
        for(const auto& d : tiles[eng]){
            bool localdense = (!concurrent && !d.comp && !d.gather && d.direct && d.act<8192 && d.wt<8192);
            bool localcomp = (!concurrent && d.comp && !d.gather && d.direct && d.act<8192 && d.wt<8192);
            if(!first_tile && !localdense && !localcomp){
                service_cur = last_retire + 5;
            }
            if(localdense && !first_tile && !prev_localdense){
                lstate.t = (long long)last_retire;
                lstate.started = true;
            }
            uint32_t taps = d.h*d.w*d.k;
            uint32_t pix = d.h*d.w;
            // Decode weights
            std::vector<std::array<int,4>> wvec;
            struct CPkt{int type=0; int bits=0; int take=0; int pop=0; int base=0; int idx[4]={0,0,0,0};};
            std::vector<CPkt> pkts;
            if(d.comp){
                uint32_t need = d.reuse ? d.k : taps;
                wvec.reserve(need);
                uint64_t bitpos = uint64_t(d.wt)*8;
                auto getbits=[&](int n)->uint32_t{
                    uint32_t v=0;
                    for(int i=0;i<n;i++,bitpos++){
                        uint32_t byteidx = uint32_t(bitpos/8);
                        int bit = (byteidx<MEMSZ) ? ((mem[byteidx]>>(bitpos%8))&1) : 0;
                        v |= uint32_t(bit)<<i;
                    }
                    return v;
                };
                auto sb=[&](uint32_t v)->int{ return v>=128 ? int(v)-256 : int(v); };
                while(wvec.size()<need){
                    uint32_t tag=getbits(2);
                    if(tag==0){
                        std::array<int,4> v{};
                        for(int i=0;i<4;i++) v[i]=sb(getbits(8));
                        wvec.push_back(v);
                        { CPkt pk; pk.type=0; pk.bits=34; pkts.push_back(pk); }
                    }else if(tag==1){
                        uint32_t run=getbits(4)+1;
                        uint32_t take=std::min<uint32_t>(run, need-uint32_t(wvec.size()));
                        for(uint32_t i=0;i<take;i++) wvec.push_back({0,0,0,0});
                        { CPkt pk; pk.type=1; pk.bits=6; pk.take=int(take); pkts.push_back(pk); }
                    }else if(tag==2){
                        if(getbits(1)){
                            uint32_t base=getbits(4);
                            for(int i=0;i<4;i++){ int v=sb(getbits(8)); pal[(base+i)&15]=v; }
                            epoch=(epoch+1)&15;
                            { CPkt pk; pk.type=3; pk.bits=39; pk.base=int(base); pkts.push_back(pk); }
                        }else{
                            std::array<int,4> v{};
                            CPkt pk; pk.type=2; pk.bits=19;
                            for(int i=0;i<4;i++){ uint32_t pi=getbits(4); pk.idx[i]=int(pi); v[i]=pal[pi]; }
                            wvec.push_back(v);
                            pkts.push_back(pk);
                        }
                    }else{
                        uint32_t mask=getbits(4); std::array<int,4> v{};
                        int pop=0;
                        for(int i=0;i<4;i++){ if(mask>>i&1){ v[i]=sb(getbits(8)); pop++; } }
                        wvec.push_back(v);
                        { CPkt pk; pk.type=4; pk.bits=6+8*pop; pk.pop=pop; pkts.push_back(pk); }
                    }
                }
            }
            // Per-tap functional data
            std::vector<int> beats_arr(taps,0);
            std::vector<uint32_t> act_lines(taps,0), wt_lines(taps,0), out_addrs(pix,0);
            std::vector<char> act_breaks(taps,0);
            std::vector<uint32_t> pix_res(pix,0);
            std::vector<uint32_t> idxv_arr(taps,0);
            std::vector<int32_t> act_addr_arr(taps,-1);
            for(uint32_t p=0;p<pix;p++){
                uint32_t r = d.w ? p/d.w : 0;
                uint32_t c = d.w ? p%d.w : 0;
                out_addrs[p]=d.out+4*p*d.out_stride;
                uint32_t acc=0;
                for(uint32_t tt=0;tt<d.k;tt++){
                    uint32_t j=p*d.k+tt;
                    if(tt==0 && c==0 && j>0) act_breaks[j]=1;
                    std::array<int,4> av{}, wv{};
                    uint32_t aaddr=0;
                    if(!d.gather){
                        aaddr = d.act + 4*(r*d.act_stride + c*d.k + tt);
                        uint32_t word=read_word(aaddr);
                        for(int i=0;i<4;i++) av[i]=sbyte(word,i);
                    }else{
                        uint16_t iv=read_half(d.idx+2*j);
                        idxv_arr[j]=iv;
                        if(iv==0xffff){ av={0,0,0,0}; aaddr=d.act; }
                        else{
                            aaddr=d.act + 4*(r*d.act_stride + (iv&0xfff));
                            act_addr_arr[j]=int32_t(aaddr);
                            uint32_t word=read_word(aaddr);
                            for(int i=0;i<4;i++) av[i]=sbyte(word,i);
                        }
                    }
                    act_lines[j]=aaddr/32;
                    uint32_t wi = d.reuse ? tt : j;
                    if(d.comp){ wv = wvec[wi]; wt_lines[j]=d.wt/32; }
                    else{
                        uint32_t waddr=d.wt+4*wi;
                        wt_lines[j]=waddr/32;
                        uint32_t word=read_word(waddr);
                        for(int i=0;i<4;i++) wv[i]=sbyte(word,i);
                    }
                    int pairs=0; int prod=0;
                    for(int i=0;i<4;i++){ if(av[i] && wv[i]) pairs++; prod += av[i]*wv[i]; }
                    acc += uint32_t(prod);
                    beats_arr[j]= pairs ? (pairs+1)/2 : 0;
                }
                uint32_t res;
                if(d.post==0){ res=acc; }
                else{
                    int32_t sacc = static_cast<int32_t>(acc);
                    int32_t s = sacc + int32_t((d.ch ^ 0x15u)) - 32;
                    int32_t q = s<0 ? 0 : (s>>2);
                    if(d.post==2 && q>255) q=255;
                    res=uint32_t(q);
                }
                pix_res[p]=res;
            }
            std::vector<uint64_t> retire_times(pix,0);
            if(localcomp){
                // COMP decoder ready times + tap-level scanner (fit to local COMP DIRECT probes)
                uint64_t t0 = first_tile ? 4 : (last_retire+1);
                std::vector<uint64_t> wready;
                wready.reserve(d.reuse?d.k:taps);
                {
                    uint64_t dec=t0; uint64_t bitp=0;
                    uint64_t pal_ready[16]={};
                    uint64_t reload_free=0;
                    for(const auto& pk: pkts){
                        uint64_t a=bitp/256;
                        uint64_t b= pk.bits? (bitp+uint64_t(pk.bits)-1)/256 : a;
                        if(b>a) dec += (b-a);
                        bitp += uint64_t(pk.bits);
                        if(pk.type==3){
                            if(dec<reload_free) dec=reload_free;
                            uint64_t start=dec; dec+=1;
                            for(int j=0;j<4;j++) pal_ready[(pk.base+j)&15]=start+(j<2?2:3);
                            reload_free=start+3;
                        }else if(pk.type==2){
                            for(int j=0;j<4;j++) dec=std::max(dec,pal_ready[pk.idx[j]&15]);
                            dec+=1; wready.push_back(dec);
                        }else if(pk.type==1){
                            uint64_t start=dec;
                            for(int i=0;i<pk.take;i++) wready.push_back(start+uint64_t(i/2)+1);
                            dec += uint64_t((pk.take+1)/2);
                        }else if(pk.type==4){
                            dec += uint64_t(1 + (pk.pop? (pk.pop+1)/2 : 0));
                            wready.push_back(dec);
                        }else{
                            dec+=1; wready.push_back(dec);
                        }
                    }
                }
                const uint64_t post=4;
                auto wr=[&](uint32_t j)->uint64_t{
                    if(wready.empty()) return 0;
                    uint32_t ii = d.reuse ? (j%d.k) : j;
                    return ii<wready.size()? wready[ii] : wready.back();
                };
                uint64_t t=t0; uint32_t tap=0; bool in_beat=false; int left=0; int wake_left=0;
                while(tap<taps){
                    if(wake_left>0){ wake_left--; t++; continue; }
                    if(in_beat){
                        left--; t++;
                        if(left==0){ in_beat=false; tap++; comp_last_beat_end=t; if(tap%d.k==0 && tap>0) retire_times[tap/d.k-1]=t+post; }
                        continue;
                    }
                    if(t<wr(tap)){ t++; continue; }
                    int b=beats_arr[tap];
                    if(b>0){
                        uint64_t gap = t - (comp_first_beat?0:comp_last_beat_end);
                        if(gap>=16){ wake_left=2; t++; comp_last_beat_end=t; comp_first_beat=false; continue; }
                        comp_first_beat=false;
                        left=b-1; t++;
                        if(left==0){ tap++; comp_last_beat_end=t; if(tap%d.k==0 && tap>0) retire_times[tap/d.k-1]=t+post; }
                        else in_beat=true;
                    }else{
                        int cnt=1; uint32_t pix_end=(tap/d.k+1)*d.k;
                        if(tap+1<pix_end && beats_arr[tap+1]==0 && t>=wr(tap+1)) cnt=2;
                        for(int i=0;i<cnt;i++){ tap++; if(tap%d.k==0 && tap>0) retire_times[tap/d.k-1]=t+1+post; }
                        t++;
                    }
                }
                last_retire = pix?retire_times[pix-1]:0;
            }else if(localdense){
                auto rt = run_local_tile(beats_arr,int(d.k),act_lines,wt_lines,out_addrs,act_breaks,lstate);
                long long adj = 1 + (d.reuse?2:0);
                for(uint32_t p=0;p<pix;p++){
                    long long v=(p<rt.size()?rt[p]:0)+adj;
                    retire_times[p]=uint64_t(v<0?0:v);
                }
                lstate.t+=adj; lstate.bank_busy[0]+=adj; lstate.bank_busy[1]+=adj; lstate.port_busy+=adj;
                last_retire = pix?retire_times[pix-1]:0;
            }else{
                if(!tsstate.started && !first_tile){ tsstate.t=(long long)last_retire; tsstate.started=true; }
                TsTileIn tin;
                tin.beats=beats_arr; tin.k=int(d.k);
                tin.gather=d.gather; tin.comp=d.comp; tin.reuse=d.reuse; tin.bypass=d.bypass; tin.direct=d.direct;
                tin.post=int(d.post); tin.ch=d.ch;
                tin.act_lines=act_lines; tin.act_breaks=act_breaks;
                tin.idxv=idxv_arr; tin.act_addr=act_addr_arr; tin.idx_base=d.idx;
                tin.wt_lines=wt_lines; tin.wt_base=d.wt;
                for(const auto& pk: pkts){ TsPkt q; q.type=pk.type; q.bits=pk.bits; q.take=pk.take; q.pop=pk.pop; q.base=pk.base; for(int i=0;i<4;i++) q.idx[i]=pk.idx[i]; tin.pkts.push_back(q); }
                tin.out_addrs=out_addrs;
                if(concurrent){
                    conc_in[eng].push_back(tin);
                    conc_res[eng].push_back(pix_res);
                    for(uint32_t p=0;p<pix;p++) retire_times[p]=0;
                    last_retire=0;
                }else{
                long long ts_drain=0;
                auto rt = ts_run_tile(tin, tsstate, ts_drain);
                long long adj = 1 + (d.reuse?2:0);
                for(uint32_t p=0;p<pix;p++){
                    long long v=(p<rt.size()?rt[p]:0)+adj;
                    retire_times[p]=uint64_t(v<0?0:v);
                }
                tsstate.t+=adj; tsstate.sh.bank_busy[0]+=adj; tsstate.sh.bank_busy[1]+=adj; tsstate.port_busy+=adj;
                last_retire = pix?retire_times[pix-1]:0;
                if(!d.direct){
                    uint64_t tile_done = uint64_t((ts_drain+adj+1)<0?0:(ts_drain+adj+1));
                    uint64_t extra = tile_done>last_retire ? tile_done-last_retire : 1;
                    drain=std::max<uint64_t>(drain,extra);
                }
                }
            }
            if(!concurrent){
            for(uint32_t p=0;p<pix;p++){
                crc.word(pix_res[p]);
                last_retire_all = std::max(last_retire_all, retire_times[p]);
                events.push_back({retire_times[p], eng, d.k, crc.value(), seq++});
            }
            }
            prev_localdense = localdense;
            first_tile=false;
            (void)epoch;
        }
    }

    if(concurrent){
        std::vector<long long> retire_out[2];
        long long conc_drain=0;
        ts_run_concurrent(conc_in, retire_out, conc_drain);
        for(int eng=0; eng<2; eng++){
            Crc crc;
            long long adj_prefix=0;
            size_t pix_base=0;
            uint64_t eng_last=0;
            for(size_t ti=0; ti<conc_in[eng].size(); ti++){
                const auto& d = tiles[eng][ti];
                long long adj = 1 + (d.reuse?2:0);
                adj_prefix += adj;
                uint32_t pix = d.h*d.w;
                for(uint32_t p=0;p<pix;p++){
                    crc.word(conc_res[eng][ti][p]);
                    long long raw = (pix_base+p < retire_out[eng].size()) ? retire_out[eng][pix_base+p] : 0;
                    uint64_t rt = uint64_t(std::max<long long>(0, raw + adj_prefix));
                    last_retire_all = std::max(last_retire_all, rt);
                    eng_last = std::max(eng_last, rt);
                    events.push_back({rt, eng, d.k, crc.value(), seq++});
                }
                pix_base += pix;
            }
            if(conc_drain>0 && eng_last>0){
                uint64_t extra = 1;
                long long td = conc_drain + adj_prefix + 1;
                if(td > (long long)eng_last) extra = uint64_t(td - (long long)eng_last);
                drain = std::max<uint64_t>(drain, extra);
            }
        }
    }

    // DMA engine: burst model for external source reads (banks + shared bus)
    {
        Crc crc;
        // Build ordered line list grouped into bursts of up to 4 lines within a row
        struct DLine{uint32_t src; uint32_t dst;};
        std::vector<std::vector<DLine>> bursts;
        bool any_ext_dst=false;
        for(const auto& d: dmas){
            if(d.dst>=0x800000u) any_ext_dst=true;
            for(uint32_t r=0;r<d.rows;r++){
                uint32_t l=0;
                while(l<d.lines){
                    uint32_t n=std::min<uint32_t>(4,d.lines-l);
                    std::vector<DLine> b;
                    for(uint32_t i=0;i<n;i++)
                        b.push_back({d.src+32*(r*d.src_stride+l+i), d.dst+32*(r*d.dst_stride+l+i)});
                    bursts.push_back(b);
                    l+=n;
                }
            }
        }
        if(any_ext_dst) drain=std::max<uint64_t>(drain,29);
        uint64_t bank_last[4]={0,0,0,0};
        int64_t bank_page[4]={-1,-1,-1,-1};
        bool bank_open[4]={false,false,false,false};
        uint64_t bus_free=2;
        uint64_t cur_ext=5; bool first_desc=true; (void)first_desc;
        for(const auto& b: bursts){
            bool ext_dst = b[0].dst>=0x800000u;
            if(ext_dst){
                for(const auto& ln: b){
                    for(int i=0;i<32;i++) crc.byte(ln.src+uint32_t(i)<MEMSZ?mem[ln.src+uint32_t(i)]:0);
                    cur_ext += 11;
                    uint64_t ct=std::max(cur_ext,bus_free);
                    last_retire_all=std::max(last_retire_all,ct);
                    events.push_back({ct,2,8,crc.value(),seq++});
                }
                continue;
            }
            uint64_t bstart=bus_free;
            uint64_t ready[4]={0,0,0,0};
            for(size_t j=0;j<b.size();j++){
                uint32_t addr=b[j].src;
                int bank=int((addr>>5)&3u);
                int64_t page=int64_t(addr>>14);
                uint64_t lat=4;
                if(bstart-bank_last[bank]>=24) lat+=8+3;
                else if(!bank_open[bank]) lat+=3;
                else if(bank_page[bank]!=page) lat+=6;
                ready[j]=bstart+lat;
                bank_page[bank]=page; bank_open[bank]=true;
                bank_last[bank]=bstart;
            }
            uint64_t bus=bus_free;
            for(size_t j=0;j<b.size();j++){
                uint32_t addr=b[j].src;
                for(int i=0;i<32;i++) crc.byte(addr+uint32_t(i)<MEMSZ?mem[addr+uint32_t(i)]:0);
                if(j>0 && (addr>>7)!=((addr-32)>>7)) bus+=1;
                bus=std::max(bus,ready[j]);
                bus+=4;
                last_retire_all=std::max(last_retire_all,bus);
                events.push_back({bus,2,8,crc.value(),seq++});
            }
            bus_free=bus;
            for(const auto& ln: b) bank_last[(ln.src>>5)&3u]=bus;
        }
    }

    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b){
        if(a.time!=b.time) return a.time<b.time;
        if(a.eng!=b.eng) return a.eng<b.eng;
        return a.seq<b.seq;
    });

    uint64_t total64 = events.empty() ? 1 : (last_retire_all + drain);
    bool done = total64 <= limit;
    uint64_t eff_total = done ? total64 : limit;
    if(eff_total==0) eff_total=1;
    status = done ? 1 : 2;
    total = uint32_t(eff_total);

    std::array<uint32_t,3> cnt{};
    std::array<uint32_t,3> crcv{};
    std::array<uint64_t,3> last_ck{};
    std::array<uint32_t,3> ckidx{};
    for(const auto& e: events){
        if(!done && e.time>limit) continue;
        uint32_t old=cnt[e.eng];
        cnt[e.eng]+=e.add;
        crcv[e.eng]=e.crc_after;
        if(cnt[e.eng]/128 > old/128){
            ckidx[e.eng]++;
            uint64_t delta = e.time - last_ck[e.eng];
            last_ck[e.eng]=e.time;
            // Clamp for harness sanity; model should keep delta>=1 and time<=total
            uint64_t clamped_time = std::min<uint64_t>(e.time, eff_total);
            (void)clamped_time;
            ckpts.push_back({uint32_t(e.eng), ckidx[e.eng], uint32_t(delta), e.crc_after});
        }
    }
    counts=cnt; crcs=crcv;
    if((!done && total==0) || total==0) total=1;
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay){
    uint64_t addr = tx.get_address();
    unsigned char* data = tx.get_data_ptr();
    uint32_t len = tx.get_data_length();
    bool is_write = tx.get_command()==tlm::TLM_WRITE_COMMAND;
    bool is_read = tx.get_command()==tlm::TLM_READ_COMMAND;
    tx.set_response_status(tlm::TLM_OK_RESPONSE);

    if(addr < MEMSZ){
        if(is_write){
            uint32_t n = std::min<uint32_t>(len, MEMSZ-uint32_t(addr));
            std::memcpy(&mem[size_t(addr)], data, n);
        }else if(is_read){
            uint32_t n = std::min<uint32_t>(len, MEMSZ-uint32_t(addr));
            std::memcpy(data, &mem[size_t(addr)], n);
        }
        return;
    }
    if(addr==0x10000000 && is_write && len>=4){
        uint32_t v=get32(data);
        if(v&2u){ reset_state(); }
        else if(v&1u){
            run_sim();
            delay += sc_core::sc_time(total, sc_core::SC_NS);
        }
        return;
    }
    if(addr==0x10000004 && is_write && len>=4){ max_cycles_reg=get32(data); return; }
    if((addr==0x10000020 || addr==0x10000040) && is_write && len>=32){
        int eng = (addr==0x10000040)?1:0;
        TileDesc d;
        d.act=get32(data+0); d.wt=get32(data+4); d.idx=get32(data+8); d.out=get32(data+12);
        uint32_t f=get32(data+16);
        d.ch=f&0xff; d.k=(f>>8)&0xff; d.w=(f>>16)&0xff; d.h=(f>>24)&0xff;
        uint32_t s=get32(data+20);
        d.act_stride=s&0xffff; d.out_stride=(s>>16)&0xffff;
        uint32_t fl=get32(data+24);
        d.comp=fl&1; d.gather=fl>>1&1; d.reuse=fl>>2&1; d.bypass=fl>>3&1; d.direct=fl>>4&1; d.post=(fl>>5)&3;
        tiles[eng].push_back(d);
        return;
    }
    if(addr==0x10000060 && is_write && len>=20){
        DmaDesc d;
        d.src=get32(data+0); d.dst=get32(data+4);
        uint32_t a=get32(data+8); d.lines=a&0xffff; d.rows=(a>>16)&0xffff;
        uint32_t b=get32(data+12); d.src_stride=b&0xffff; d.dst_stride=(b>>16)&0xffff;
        dmas.push_back(d);
        return;
    }
    if(addr==0x10000100 && is_read){
        unsigned char buf[48]={};
        put32(buf+0,status); put32(buf+4,total);
        put32(buf+8,counts[0]); put32(buf+12,counts[1]); put32(buf+16,counts[2]);
        put32(buf+20,crcs[0]); put32(buf+24,crcs[1]); put32(buf+28,crcs[2]);
        put32(buf+32,uint32_t(ckpts.size()));
        std::memcpy(data,buf,std::min<uint32_t>(len,48));
        return;
    }
    if(addr>=0x10001000 && is_read){
        uint32_t n=uint32_t((addr-0x10001000)/16);
        unsigned char buf[16]={};
        if(n<ckpts.size()){
            put32(buf+0,ckpts[n].eng); put32(buf+4,ckpts[n].idx);
            put32(buf+8,ckpts[n].delta); put32(buf+12,ckpts[n].crc);
        }
        std::memcpy(data,buf,std::min<uint32_t>(len,16));
        return;
    }
    // Unknown but harmless accesses succeed with zero data.
    if(is_read) std::memset(data,0,len);
}
