#pragma once
#include <cstdint>
#include <vector>
#include <deque>
#include <array>
#include <algorithm>
#include <cstring>
#include <functional>

// Unified cycle simulator (steppable, two engines sharing memory system).
// Ported from Python reference models (cycsim7, gsim, asim, fit_comp2).

struct TsMemState {
    int32_t sets[64][4];
    uint8_t lru[64][4];
    struct Pend { uint32_t line; long long t; };
    std::vector<Pend> pending;
    long long backing_free=0;
    long long cbank_free[2]={0,0};
    long long bank_free[4]={0,0,0,0};
    long long bank_last[4]={0,0,0,0};
    long long bank_lastdone[4]={0,0,0,0};
    int32_t bank_page[4];
    bool bank_open[4];
    long long clast[2]={0,0};
    TsMemState(){ std::memset(sets,-1,sizeof(sets)); for(int s=0;s<64;s++) for(int w=0;w<4;w++) lru[s][w]=uint8_t(w); std::memset(bank_page,-1,sizeof(bank_page)); std::memset(bank_open,0,sizeof(bank_open)); }
    bool cache_has(uint32_t line) const { int st=line%64; int32_t tag=int32_t(line/64); for(int w=0;w<4;w++) if(sets[st][w]==tag) return true; return false; }
    long long pending_get(uint32_t line) const { for(auto& p: pending) if(p.line==line) return p.t; return -1; }
    void pending_set(uint32_t line, long long t){ for(auto& p: pending){ if(p.line==line){ p.t=t; return; } } pending.push_back({line,t}); }
    void pending_del(uint32_t line){ for(size_t i=0;i<pending.size();i++){ if(pending[i].line==line){ pending.erase(pending.begin()+i); return; } } }
    void cache_touch(uint32_t line){
        int st=line%64; int32_t tag=int32_t(line/64);
        for(int w=0;w<4;w++) if(sets[st][w]==tag){
            int pos=-1; for(int i=0;i<4;i++) if(lru[st][i]==w) pos=i;
            for(int i=pos;i<3;i++) lru[st][i]=lru[st][i+1];
            lru[st][3]=uint8_t(w); return; }
    }
    void cache_fill(uint32_t line){
        int st=line%64; int32_t tag=int32_t(line/64);
        for(int w=0;w<4;w++) if(sets[st][w]==tag){ cache_touch(line); return; }
        int w=lru[st][0];
        int32_t old=sets[st][w];
        if(old>=0) pending_del(uint32_t(old)*64+uint32_t(st));
        sets[st][w]=tag;
        for(int i=0;i<3;i++) lru[st][i]=lru[st][i+1];
        lru[st][3]=uint8_t(w);
    }
};

struct TsJob {
    int kind=0; int eng=0; int si=0; int sg=0;
    uint32_t line=0; long long seq=0;
    bool miss=false; bool ext=false; int bank=0; int par=0; bool gq=false; bool is_write=false;
    long long elig=0; long long done_bank=0; int ctrl=-1;
};

struct TsMemSys {
    TsMemState& mem;
    std::deque<TsJob> miss_q[2];
    long long ctrl_free[2]={0,0};
    std::vector<TsJob> bus_jobs;
    long long bus_free=0;
    int bus_dir=-1; //0 read 1 write
    long long seq_ctr=0;
    struct Ev { long long t; TsJob job; };
    std::vector<Ev> pending_ev;
    struct Done { long long t; int kind; int eng; int si; int sg; };
    std::vector<Done> done;
    std::vector<TsJob> waiters;
    explicit TsMemSys(TsMemState& m): mem(m) {}
    static constexpr long long INF64 = (long long)4e14;
    void start_backing(TsJob job, long long t){
        long long start=std::max(t, mem.backing_free);
        mem.backing_free=start+6;
        pending_ev.push_back({start+8, job});
    }
    void start_ext(TsJob job, long long t){
        uint32_t line=job.line; uint32_t addr=line*32;
        int b=int(line%4); int32_t page=int32_t(addr>>14);
        long long start=std::max(t, mem.bank_free[b]);
        long long idle_ref=std::max(mem.bank_last[b], mem.bank_lastdone[b]);
        long long lat;
        if(start-idle_ref>=16) lat=8+7;
        else if(!mem.bank_open[b]) lat=7;
        else if(mem.bank_page[b]!=page) lat=10;
        else lat=4;
        job.done_bank=start+lat; job.bank=b; job.ext=true;
        mem.bank_free[b]=start+2;
        mem.bank_lastdone[b]=start+lat;
        mem.bank_page[b]=page; mem.bank_open[b]=true;
        bus_jobs.push_back(job);
    }
    void start_sub(TsJob job, long long t){
        if(job.line*32<65536) start_backing(job,t); else start_ext(job,t);
    }
    void issue(int kind, int eng, int si, int sg, uint32_t line, long long t, bool bypass){
        TsJob job; job.kind=kind; job.eng=eng; job.si=si; job.sg=sg; job.line=line; job.seq=++seq_ctr;
        if(bypass){ start_sub(job,t); return; }
        int par=int((line%64)&1); job.par=par;
        mem.clast[par]=t;
        if(kind==1){ job.gq=true; job.elig=t+1; miss_q[par].push_back(job); return; }
        if(mem.cache_has(line)){
            long long st=std::max(t, mem.cbank_free[par]);
            mem.cbank_free[par]=st+1;
            long long pv=mem.pending_get(line);
            if(pv>=0 && pv>t){
                if(pv<INF64) pending_ev.push_back({pv,job});
                else waiters.push_back(job);
            }else pending_ev.push_back({st+2,job});
            mem.cache_touch(line);
            return;
        }
        if(kind==1){ // gather-origin: serialize through miss controller even on hit
            job.gq=true; job.elig=t+1; miss_q[par].push_back(job); return;
        }
        job.miss=true;
        mem.cache_fill(line);
        mem.pending_set(line, INF64);
        job.elig=t+1;
        miss_q[par].push_back(job);
    }
    void issue_write(int eng, uint32_t line, long long t){
        TsJob job; job.kind=2; job.eng=eng; job.line=line; job.seq=++seq_ctr; job.is_write=true;
        start_ext(job,t);
    }
    void complete(const TsJob& job, long long tm){
        if(job.is_write){ if(job.ext) mem.bank_last[job.bank]=tm; done.push_back({tm,2,job.eng,0,0}); return; }
        if(job.ext) mem.bank_last[job.bank]=tm;
        if(job.miss){
            long long rdy=tm+1+2;
            uint32_t line=job.line;
            if(mem.pending_get(line)>=INF64) mem.pending_set(line,rdy);
            for(size_t i=0;i<waiters.size();){
                if(waiters[i].line==line){ done.push_back({std::max(rdy,tm), waiters[i].kind, waiters[i].eng, waiters[i].si, waiters[i].sg}); waiters.erase(waiters.begin()+i); }
                else i++;
            }
            if(job.ctrl>=0) ctrl_free[job.ctrl]=rdy;
            done.push_back({rdy, job.kind, job.eng, job.si, job.sg});
        }else done.push_back({tm, job.kind, job.eng, job.si, job.sg});
    }
    void tick(long long t){
        for(size_t i=0;i<pending_ev.size();){
            if(pending_ev[i].t<=t){ TsJob j=pending_ev[i].job; long long tm=pending_ev[i].t; pending_ev.erase(pending_ev.begin()+i); complete(j,tm); }
            else i++;
        }
        for(int mpar=0;mpar<2;mpar++){
            while(!miss_q[mpar].empty() && t>=ctrl_free[mpar] && miss_q[mpar].front().elig<=t){
                TsJob job=miss_q[mpar].front(); miss_q[mpar].pop_front();
                if(job.gq && !job.miss){
                    long long pv=mem.pending_get(job.line);
                    if(mem.cache_has(job.line) && (pv<0 || pv<=t)){
                        ctrl_free[mpar]=t+2; job.ctrl=-1;
                        pending_ev.push_back({t+2,job});
                        mem.cache_touch(job.line);
                        continue;
                    }else if(mem.cache_has(job.line) && pv>t && pv<INF64){
                        ctrl_free[mpar]=pv; job.ctrl=-1;
                        pending_ev.push_back({pv,job});
                        continue;
                    }else if(mem.cache_has(job.line) && pv>=INF64){
                        ctrl_free[mpar]=t+2; job.ctrl=-1;
                        waiters.push_back(job);
                        continue;
                    }else{
                        job.miss=true;
                        mem.cache_fill(job.line);
                        mem.pending_set(job.line, INF64);
                    }
                }
                ctrl_free[mpar]=INF64; job.ctrl=mpar;
                start_sub(job,t);
            }
        }
        while(bus_free<=t){
            int best=-1;
            for(size_t i=0;i<bus_jobs.size();i++){
                if(bus_jobs[i].done_bank<=t){
                    if(best<0 || bus_jobs[i].done_bank<bus_jobs[best].done_bank || (bus_jobs[i].done_bank==bus_jobs[best].done_bank && bus_jobs[i].seq<bus_jobs[best].seq)) best=int(i);
                }
            }
            if(best<0) break;
            TsJob job=bus_jobs[best]; bus_jobs.erase(bus_jobs.begin()+best);
            int dir = job.is_write?1:0;
            long long bus_end=t+4+((bus_dir>=0 && bus_dir!=dir)?2:0);
            bus_dir=dir; bus_free=bus_end;
            complete(job,bus_end);
        }
    }
};

struct TsShared {
    TsMemState mem;
    TsMemSys ms;
    long long bank_busy[2]={0,0};
    int rr_bank[2]={0,0};
    long long bank_free_acc[4]={0,0,0,0};
    long long rmw_issue_free=0;
    long long slot_free[32]={0};
    // shared vector unit + write skid
    struct VecReq { int eng; std::vector<int> gpix; uint32_t out0; };
    std::deque<VecReq> vec_q;
    bool vec_busy=false; long long vec_done_t=0; VecReq vec_cur{0,{},0};
    std::vector<long long> wr_skid; // backing write completion times
    int wr_outstanding=0;
    long long last_drain=0;
    TsShared(): ms(mem) {}
};

struct TsPkt { int type=0; int bits=0; int take=0; int pop=0; int base=0; int idx[4]={0,0,0,0}; };

struct TsTileIn {
    std::vector<int> beats;
    int k=1;
    bool gather=false, comp=false, reuse=false, bypass=false, direct=true;
    int post=0;
    uint32_t ch=0;
    std::vector<uint32_t> act_lines;
    std::vector<char> act_breaks;
    std::vector<uint32_t> idxv;
    std::vector<int32_t> act_addr;
    uint32_t idx_base=0;
    std::vector<uint32_t> wt_lines;
    std::vector<TsPkt> pkts;
    uint32_t wt_base=0;
    std::vector<uint32_t> out_addrs;
};

struct TsSeg { uint32_t line=0; int start=0; int end=0; };
inline std::vector<TsSeg> ts_make_segs(const std::vector<uint32_t>& lines, const std::vector<char>* breaks){
    std::vector<TsSeg> segs;
    for(size_t i=0;i<lines.size();i++){
        bool br = breaks && (*breaks)[i];
        if(!segs.empty() && segs.back().line==lines[i] && !br) segs.back().end=int(i)+1;
        else segs.push_back({lines[i], int(i), int(i)+1});
    }
    return segs;
}

struct TsEngine {
    int eng=0;
    TsShared* sh=nullptr;
    // persistent across tiles
    long long idle_since=0;
    long long port_busy=0;
    int last_read=1;
    bool started=false;
    int cum_pix=0; // cumulative pixels retired-counter base for next tile
    std::vector<long long> retire_all; // by cumulative pixel index
    // per-tile state
    bool active=false;
    TsTileIn in;
    int taps=0, npix=0, k=1;
    long long start_cycle=0;
    int tile_pix_base=0;
    std::vector<long long> retire;
    // streams
    struct Stream { std::vector<TsSeg> segs; std::vector<int> t2s; int cap=0; int next_issue=0; int consumed=-1; std::vector<char> ready; };
    Stream streams[2];
    std::vector<uint32_t> bub_act, bub_wt;
    std::vector<TsSeg> bub_segs_act, bub_segs_wt;
    std::vector<int> bub_t2s_act, bub_t2s_wt;
    // comp decoder
    std::vector<long long> wready;
    int nvec_comp=0;
    size_t dec_pkt=0; long long dec_free=0; long long dec_bitpos=0; long long pal_ready[16]={0}; long long reload_free=0; int dec_vec=0;
    // gather
    struct Slot { int32_t line=-1; bool ready=false; int ref=0; int left=0; };
    std::vector<Slot> slots;
    std::deque<int> act_fetch_q;
    std::deque<std::pair<int,int>> gfifo;
    int inspected=0; long long n_asm=0;
    std::vector<long long> assembled;
    // local fetch/write pendings
    struct Pend { long long t; int kind; int si; int sg; };
    std::vector<Pend> fetch_pending;
    std::deque<int> bank_q[2];
    std::vector<std::pair<long long,int>> write_pending_ret, scheduled_writes;
    // ACC
    bool ACC=false;
    std::deque<std::pair<int,int>> skid; std::deque<long long> skid_elig;
    std::vector<std::pair<long long,int>> rmw_pending;
    std::vector<long long> pix_scan_done, pix_ready, slot_drain;
    std::vector<int> pix_taps_left;
    std::vector<char> pix_zero;
    std::deque<int> fifo; int next_fifo_pix=0;
    std::vector<int> chain; uint32_t chain_line=0; bool chain_has=false;
    long long zero_last=0; int zero_cnt=0;
    int vec_post=0;
    // scanner
    int tap=0; int beat_left=0; bool in_beat=false; int bubble_left=0; int wake_left=0;

    void load_tile(const TsTileIn& tin, long long now){
        in=tin; k=in.k; taps=int(in.beats.size()); npix=k>0? taps/k:0;
        retire.assign(npix,-1);
        tile_pix_base=cum_pix;
        // bubble lines
        bub_act.assign(taps,0); bub_wt.assign(taps,0);
        for(int i=0;i<taps;i++){
            if(in.gather){ int32_t a=in.act_addr[i]; bub_act[i]= a>=0? uint32_t(a)/32 : (i? bub_act[i-1]:0); }
            else bub_act[i]=in.act_lines[i];
            if(in.comp){ bub_wt[i]= in.wt_base/32 + uint32_t((in.reuse? (i%k) : i)/8); }
            else bub_wt[i]=in.wt_lines[i];
        }
        bub_segs_act=ts_make_segs(bub_act, in.gather? nullptr : &in.act_breaks);
        bub_segs_wt=ts_make_segs(bub_wt, nullptr);
        bub_t2s_act.assign(taps,0); bub_t2s_wt.assign(taps,0);
        for(size_t s=0;s<bub_segs_act.size();s++) for(int i=bub_segs_act[s].start;i<bub_segs_act[s].end;i++) bub_t2s_act[i]=int(s);
        for(size_t s=0;s<bub_segs_wt.size();s++) for(int i=bub_segs_wt[s].start;i<bub_segs_wt[s].end;i++) bub_t2s_wt[i]=int(s);
        // streams
        for(int si=0;si<2;si++){ streams[si]=Stream(); }
        if(in.gather){
            int nidx=(taps+15)/16;
            for(int s=0;s<nidx;s++) streams[0].segs.push_back({(in.idx_base+32*uint32_t(s))/32, s*16, std::min(taps,(s+1)*16)});
            streams[0].cap=2;
        }else{
            streams[0].segs=ts_make_segs(in.act_lines,&in.act_breaks);
            streams[0].cap=4;
            streams[0].t2s.assign(taps,0);
            for(size_t s=0;s<streams[0].segs.size();s++) for(int i=streams[0].segs[s].start;i<streams[0].segs[s].end;i++) streams[0].t2s[i]=int(s);
        }
        long long total_bits=0; nvec_comp=0;
        if(in.comp){
            for(auto& pk: in.pkts){ total_bits+=pk.bits; nvec_comp += (pk.type==1? pk.take : (pk.type==3?0:1)); }
            int nsegs=int((total_bits+255)/256);
            for(int s=0;s<nsegs;s++) streams[1].segs.push_back({in.wt_base/32+uint32_t(s), s*8, (s+1)*8});
            streams[1].cap=3;
        }else{
            streams[1].segs=ts_make_segs(in.wt_lines,nullptr);
            streams[1].cap=2;
            streams[1].t2s.assign(taps,0);
            for(size_t s=0;s<streams[1].segs.size();s++) for(int i=streams[1].segs[s].start;i<streams[1].segs[s].end;i++) streams[1].t2s[i]=int(s);
        }
        for(int si=0;si<2;si++) streams[si].ready.assign(streams[si].segs.size(),0);
        wready.assign(nvec_comp,-1);
        dec_pkt=0; dec_free=0; dec_bitpos=0; reload_free=0; dec_vec=0;
        for(int i=0;i<16;i++) pal_ready[i]=0;
        slots.clear(); act_fetch_q.clear(); gfifo.clear(); inspected=0; n_asm=0;
        assembled.assign(taps,-1);
        fetch_pending.clear(); write_pending_ret.clear(); scheduled_writes.clear();
        bank_q[0].clear(); bank_q[1].clear();
        ACC=!in.direct;
        skid.clear(); skid_elig.clear(); rmw_pending.clear();
        pix_scan_done.assign(npix,-1); pix_ready.assign(npix,-1); slot_drain.assign(npix,-1);
        pix_taps_left.assign(npix,0); pix_zero.assign(npix,0);
        for(int p=0;p<npix;p++){ int c=0; for(int tt=0;tt<k;tt++) if(in.beats[p*k+tt]>0) c++; pix_taps_left[p]=c; pix_zero[p]=(c==0); }
        fifo.clear(); next_fifo_pix=0; chain.clear(); chain_has=false; chain_line=0;
        zero_last=0; zero_cnt=0;
        vec_post=(in.post==1?1:(in.post==2?2:0));
        tap=0; beat_left=0; in_beat=false; bubble_left=0; wake_left=0;
        start_cycle = started? now+1 : now;
        if(started) idle_since+=1;
        started=true;
        active=true;
    }
    bool tile_done() const {
        if(!active) return true;
        for(auto r: retire) if(r<0) return false;
        return true;
    }
    void finish_tile(){
        for(int p=0;p<npix;p++){
            if(int(retire_all.size())<=tile_pix_base+p) retire_all.resize(tile_pix_base+p+1,-1);
            retire_all[tile_pix_base+p]=retire[p];
        }
        cum_pix+=npix;
        active=false;
    }
    bool credit(int si){
        Stream& s=streams[si];
        return s.next_issue<int(s.segs.size()) && (s.next_issue-(s.consumed+1))<s.cap;
    }
    bool pix_pending_fn(int pp){ for(auto& e: skid) if(e.second==pp) return true; return false; }
    bool ready_tap(int tp, long long tt){
        bool a_ok;
        if(in.gather) a_ok = assembled[tp]>=0 && assembled[tp]<=tt;
        else a_ok = streams[0].ready[streams[0].t2s[tp]];
        bool w_ok;
        if(in.comp){ int vi = in.reuse? (tp%k) : tp; w_ok = vi<nvec_comp && wready[vi]>=0 && wready[vi]<=tt; }
        else w_ok = streams[1].ready[streams[1].t2s[tp]];
        return a_ok && w_ok;
    }
    void after_tap(int completed, long long tt){
        if(completed<taps && completed < taps-24 && !bub_segs_act.empty() && !bub_segs_wt.empty()){
            int asg=bub_t2s_act[completed], wsg=bub_t2s_wt[completed];
            bool a_change = bub_segs_act[asg].start==completed;
            bool w_change = bub_segs_wt[wsg].start==completed;
            if(a_change && w_change && ((bub_segs_act[asg].line&1)!=(bub_segs_wt[wsg].line&1))){
                int a0=bub_segs_act[asg].start, b0=bub_segs_act[asg].end;
                bool consec=false, allz=true;
                for(int i=a0;i<b0;i++){ if(in.beats[i]>0) allz=false; if(i+1<b0 && in.beats[i]>0 && in.beats[i+1]>0) consec=true; }
                if((consec||allz) && (bub_segs_act[asg].line%2==0)) bubble_left=1;
            }
        }
        if(!in.gather && completed>0){
            int sg=streams[0].t2s[completed-1];
            if(streams[0].segs[sg].end==completed) streams[0].consumed=sg;
        }
        if(!in.comp && completed>0){
            int sg=streams[1].t2s[completed-1];
            if(streams[1].segs[sg].end==completed) streams[1].consumed=sg;
        }
        if(ACC && completed>0){
            int tp=completed-1, pix=tp/k;
            if(in.beats[tp]>0){ skid.push_back({tp,pix}); skid_elig.push_back(tt+1); }
            if(completed%k==0){
                pix_scan_done[pix]=tt;
                if(pix_zero[pix]){
                    long long stt=tt+2;
                    if(zero_cnt>=42) stt=std::max(stt, zero_last+3);
                    zero_last=stt; zero_cnt++;
                    pix_ready[pix]=stt;
                }else if(pix_taps_left[pix]==0) pix_ready[pix]=tt;
            }
        }
        if(!ACC && completed%k==0 && completed>0){
            int pix=completed/k-1;
            scheduled_writes.push_back({tt+2,pix});
        }
    }
    // one cycle at global time t. Caller handles ms.tick(t) before, and distributes ms.done via on_done().
    void on_done(int kind_, int si, int sg, long long t){
        (void)t;
        if(kind_==0){ if(sg<int(streams[si].ready.size())) streams[si].ready[sg]=1; }
        else { if(sg<int(slots.size())) slots[sg].ready=true; }
    }
    void step(long long t){
        if(!active) return;
        // local fetch completions
        for(size_t i=0;i<fetch_pending.size();){
            if(fetch_pending[i].t<=t){ Pend p=fetch_pending[i]; fetch_pending.erase(fetch_pending.begin()+i); on_done(p.kind,p.si,p.sg,t); }
            else i++;
        }
        for(size_t i=0;i<write_pending_ret.size();){
            if(write_pending_ret[i].first<=t){ retire[write_pending_ret[i].second]=write_pending_ret[i].first; write_pending_ret.erase(write_pending_ret.begin()+i); }
            else i++;
        }
        if(t<start_cycle) return;
        if(ACC){
            for(size_t i=0;i<rmw_pending.size();){
                if(rmw_pending[i].first<=t){
                    int pp=rmw_pending[i].second; long long dt=rmw_pending[i].first;
                    rmw_pending.erase(rmw_pending.begin()+i);
                    pix_taps_left[pp]--;
                    if(pix_taps_left[pp]==0 && pix_scan_done[pp]>=0 && pix_ready[pp]<0) pix_ready[pp]=dt;
                }else i++;
            }
            {
                bool started2=true;
                while(started2){
                    started2=false;
                    if(!skid.empty()){
                        int pix=skid[0].second; int b=pix&3; int slotg=16*eng+(pix&15);
                        if(skid_elig[0]<=t && t>=sh->bank_free_acc[b] && t>=sh->rmw_issue_free && t>=sh->slot_free[slotg]){
                            sh->rmw_issue_free=t+1;
                            sh->bank_free_acc[b]=t+1;
                            sh->slot_free[slotg]=t+2;
                            rmw_pending.push_back({t+2,pix});
                            skid.pop_front(); skid_elig.pop_front();
                            started2=true;
                        }
                    }
                }
            }
            while(next_fifo_pix<npix){
                int pp=next_fifo_pix;
                if(pix_ready[pp]>=0 && pix_ready[pp]<=t && int(fifo.size())<24){ fifo.push_back(pp); slot_drain[pp]=t; next_fifo_pix++; }
                else break;
            }
            auto vec_issue=[&](){
                if(chain.empty()) return;
                TsShared::VecReq vr; vr.eng=eng; vr.out0=in.out_addrs[chain[0]];
                for(int pp: chain) vr.gpix.push_back(tile_pix_base+pp);
                // also need tile-local pix for retire: store separately via retire_pending list
                vr.gpix.push_back(-1); // marker not used; retire handled below with local list copy
                vr.gpix.pop_back();
                pending_vecs.push_back(chain);
                sh->vec_q.push_back(vr);
                chain.clear(); chain_has=false;
            };
            if(!fifo.empty()){
                int pp=fifo.front(); uint32_t ln=in.out_addrs[pp]>>5;
                if(chain_has && (ln!=chain_line || int(chain.size())>=4)) vec_issue();
                if(!chain_has){ chain_line=ln; chain_has=true; }
                fifo.pop_front(); chain.push_back(pp);
                if(int(chain.size())>=4) vec_issue();
            }
            if(chain_has && next_fifo_pix>=npix && fifo.empty()){ bool allr=true; for(int pp=0;pp<npix;pp++) if(pix_ready[pp]<0){ allr=false; break; } if(allr) vec_issue(); }
        }
        if(in.comp){
            while(dec_pkt<in.pkts.size()){
                const TsPkt& pk=in.pkts[dec_pkt];
                long long bit0=dec_bitpos, bit1=dec_bitpos+pk.bits;
                int seg0=int(bit0/256), seg1=int((bit1-1)/256);
                bool segs_ready=true;
                for(int s=seg0;s<=seg1 && s<int(streams[1].segs.size());s++) if(!streams[1].ready[s]) segs_ready=false;
                if(!segs_ready) break;
                long long start=std::max(t,dec_free);
                if(start>t) break;
                if(pk.type==3) start=std::max(start,reload_free);
                if(pk.type==2){ long long m=0; for(int j=0;j<4;j++) m=std::max(m,pal_ready[pk.idx[j]&15]); start=std::max(start,m); }
                if(start>t) break;
                int svc = pk.type==1? (pk.take+1)/2 : (pk.type==4? 1+(pk.pop? (pk.pop+1)/2:0) : 1);
                long long crossed=(bit1-1)/256 - bit0/256;
                long long start2=start+crossed;
                if(pk.type==3){
                    for(int j=0;j<4;j++) pal_ready[(pk.base+j)&15]=start2+(j<2?2:3);
                    reload_free=start2+3; dec_free=start2+svc;
                }else if(pk.type==1){
                    for(int i=0;i<pk.take;i++){ if(dec_vec<nvec_comp) wready[dec_vec]=start2+i/2+1; dec_vec++; }
                    dec_free=start2+svc;
                }else{
                    if(dec_vec<nvec_comp) wready[dec_vec]=start2+svc;
                    dec_vec++; dec_free=start2+svc;
                }
                dec_bitpos=bit1;
                streams[1].consumed=int(dec_bitpos/256)-1;
                dec_pkt++;
            }
        }
        if(in.gather){
            for(int it=0;it<2;it++){
                if(gfifo.empty()) break;
                if(n_asm-(tap+(in_beat?1:0))>=8) break;
                auto fr=gfifo.front(); int tp=fr.first, sl=fr.second;
                if(sl>=0 && !slots[sl].ready) break;
                gfifo.pop_front(); assembled[tp]=t; n_asm++;
                if(sl>=0){ slots[sl].left--; if(slots[sl].left==0) slots[sl].line=-1; }
            }
            for(int it=0;it<2;it++){
                if(inspected>=taps) break;
                int iseg=inspected/16;
                if(iseg>=int(streams[0].segs.size()) || !streams[0].ready[iseg]) break;
                if(int(gfifo.size())>=16) break;
                uint32_t iv=in.idxv[inspected];
                if(iv==0xffff || in.act_addr[inspected]<0){
                    gfifo.push_back({inspected,-1}); inspected++;
                }else{
                    uint32_t line=uint32_t(in.act_addr[inspected])/32;
                    int sl=-1;
                    for(size_t i=0;i<slots.size();i++) if(slots[i].line==int32_t(line) && slots[i].ref<8){ sl=int(i); break; }
                    if(sl<0){
                        for(size_t i=0;i<slots.size();i++) if(slots[i].line<0){ sl=int(i); break; }
                        if(sl<0 && int(slots.size())<4){ slots.push_back(Slot()); sl=int(slots.size())-1; }
                        if(sl<0) break;
                        slots[sl]=Slot(); slots[sl].line=int32_t(line);
                        act_fetch_q.push_back(sl);
                    }
                    slots[sl].ref++; slots[sl].left++;
                    gfifo.push_back({inspected,sl}); inspected++;
                }
                if(inspected%16==0) streams[0].consumed=std::max(streams[0].consumed, inspected/16-1);
            }
            if(inspected>=taps && !streams[0].segs.empty()) streams[0].consumed=int(streams[0].segs.size())-1;
        }
        for(size_t i=0;i<scheduled_writes.size();){
            if(scheduled_writes[i].first<=t){ int pix=scheduled_writes[i].second; bank_q[(in.out_addrs[pix]>>5)&1].push_back(pix); scheduled_writes.erase(scheduled_writes.begin()+i); }
            else i++;
        }
        // fetch issue
        int cand_kind=-1, cand_si=-1, cand_sg=-1; uint32_t cand_line=0;
        if(t>=port_busy){
            if(credit(1)){ cand_kind=0; cand_si=1; cand_sg=streams[1].next_issue; cand_line=streams[1].segs[cand_sg].line; }
            else if(in.gather && !act_fetch_q.empty()){ cand_kind=1; cand_si=0; cand_sg=act_fetch_q.front(); cand_line=uint32_t(slots[cand_sg].line); }
            else if(!in.gather && credit(0)){ cand_kind=0; cand_si=0; cand_sg=streams[0].next_issue; cand_line=streams[0].segs[cand_sg].line; }
            else if(in.gather && credit(0)){ cand_kind=0; cand_si=0; cand_sg=streams[0].next_issue; cand_line=streams[0].segs[cand_sg].line; }
        }
        if(cand_kind>=0 && cand_line*32>=8192){
            if(cand_kind==0){ streams[cand_si].next_issue++; last_read=cand_si; }
            else act_fetch_q.pop_front();
            sh->ms.issue(cand_kind, eng, cand_si, cand_sg, cand_line, t, in.bypass);
            port_busy=t+1;
            cand_kind=-1;
        }
        for(int b=0;b<2;b++){
            if(t<sh->bank_busy[b]) continue;
            bool has_w=!bank_q[b].empty();
            bool has_f= cand_kind>=0 && int(cand_line&1)==b;
            if(!has_w && !has_f) continue;
            int choose;
            if(has_w && has_f) choose = sh->rr_bank[b]==1?0:1;
            else choose = has_w?0:1;
            sh->rr_bank[b]= choose==0?0:1;
            if(choose==0){
                int pix=bank_q[b].front(); bank_q[b].pop_front();
                write_pending_ret.push_back({t+1,pix});
                sh->bank_busy[b]=t+1;
            }else{
                long long lat = (cand_kind==1)? 5:2;
                if(cand_kind==0){ streams[cand_si].next_issue++; last_read=cand_si; }
                else act_fetch_q.pop_front();
                fetch_pending.push_back({t+lat,cand_kind,cand_si,cand_sg});
                sh->bank_busy[b]=t+1; port_busy=t+1;
                cand_kind=-1;
            }
        }
        // scanner
        bool beat_this=false, idle_count=false;
        if(tap<taps){
            bool blocked=false;
            if(bubble_left>0){ bubble_left--; blocked=true; }
            else if(wake_left>0){ wake_left--; blocked=true; }
            else if(ACC && tap%k==0 && !in_beat && tap/k>=16 && (slot_drain[tap/k-16]<0 || slot_drain[tap/k-16]>t)) blocked=true;
            else if(!ACC && tap%k==0 && !in_beat && int(scheduled_writes.size()+bank_q[0].size()+bank_q[1].size())>=2) blocked=true;
            if(!blocked){
                if(in_beat){
                    bool hold = ACC && beat_left==1 && int(skid.size()+rmw_pending.size())>=3;
                    if(!hold){
                        beat_this=true; beat_left--;
                        if(beat_left==0){ in_beat=false; tap++; after_tap(tap,t); }
                    }
                }else if(ready_tap(tap,t)){
                    int bb=in.beats[tap];
                    if(bb>0){
                        if(idle_since>=16){ wake_left=2; idle_since=0; idle_count=true; }
                        else if(ACC && bb==1 && int(skid.size()+rmw_pending.size())>=3){ }
                        else{
                            beat_this=true; beat_left=bb-1;
                            if(beat_left==0){ tap++; after_tap(tap,t); }
                            else in_beat=true;
                        }
                    }else{
                        bool hold=false;
                        if(ACC){
                            int pix_end=(tap/k+1)*k;
                            bool completes = (tap%k==k-1) || (tap+1<pix_end && in.beats[tap+1]==0 && (tap+1)%k==k-1);
                            if(completes && pix_pending_fn(tap/k)) hold=true;
                        }
                        if(!hold){
                            int cnt=1; int pix_end=(tap/k+1)*k;
                            if(tap+1<pix_end && in.beats[tap+1]==0 && ready_tap(tap+1,t)) cnt=2;
                            idle_count=true;
                            for(int i2=0;i2<cnt;i2++){ tap++; after_tap(tap,t); }
                            if(cnt==2 && tap<taps && tap%k!=0){
                                bool ch0=bub_t2s_act[tap]!=bub_t2s_act[tap-1];
                                bool ch1=bub_t2s_wt[tap]!=bub_t2s_wt[tap-1];
                                if((ch0||ch1) && (tap-2)%k==0 && (tap%k==k-1 || in.beats[tap]>0)) bubble_left=1;
                            }
                        }
                    }
                }
            }
        }
        if(beat_this) idle_since=0; else idle_since++;
        (void)idle_count;
    }
    // vectors issued (tile-local pix lists), parallel to sh->vec_q entries from this engine
    std::deque<std::vector<int>> pending_vecs;
    void on_vec_commit(long long t){
        if(pending_vecs.empty()) return;
        auto v=pending_vecs.front(); pending_vecs.pop_front();
        for(int pp: v) retire[pp]=t;
    }
};

// shared vector-unit step (call once per cycle after engine steps)
inline void ts_vec_step(TsShared& sh, TsEngine* engs, long long t){
    for(size_t i=0;i<sh.wr_skid.size();){ if(sh.wr_skid[i]<=t){ sh.wr_skid.erase(sh.wr_skid.begin()+i); sh.wr_outstanding--; } else i++; }
    if(sh.vec_busy && sh.vec_done_t<=t && sh.wr_outstanding<2){
        int e=sh.vec_cur.eng;
        engs[e].on_vec_commit(t);
        bool ext = sh.vec_cur.out0>=65536;
        sh.wr_outstanding++;
        if(ext){
            sh.ms.issue_write(e, sh.vec_cur.out0/32, t);
        }else{
            long long wst=std::max(t,sh.mem.backing_free); sh.mem.backing_free=wst+6; sh.last_drain=wst+6;
            sh.wr_skid.push_back(wst+6);
        }
        sh.vec_busy=false;
    }
    if(!sh.vec_busy && !sh.vec_q.empty()){
        sh.vec_cur=sh.vec_q.front(); sh.vec_q.pop_front();
        sh.vec_busy=true;
        int post = engs[sh.vec_cur.eng].vec_post;
        sh.vec_done_t=t+4+post;
    }
}

// Run both engines' tile lists concurrently. retire[eng] indexed by cumulative pixel.
inline void ts_run_concurrent(const std::vector<TsTileIn> tiles[2], std::vector<long long> retire_out[2], long long& last_drain_out){
    TsShared sh;
    TsEngine engs[2];
    for(int e=0;e<2;e++){ engs[e].eng=e; engs[e].sh=&sh; }
    size_t next_tile[2]={0,0};
    long long t=0;
    auto any_work=[&](){
        for(int e=0;e<2;e++) if(engs[e].active || next_tile[e]<tiles[e].size()) return true;
        return false;
    };
    long long guard=0;
    while(any_work()){
        if(++guard>4000000) break;
        for(int e=0;e<2;e++){
            if(!engs[e].active && next_tile[e]<tiles[e].size()){
                engs[e].load_tile(tiles[e][next_tile[e]], t);
                next_tile[e]++;
            }
        }
        sh.ms.tick(t);
        if(!sh.ms.done.empty()){
            // done entries with time<=t apply now; future ones go to engine fetch_pending via on_done delay: approximate by holding in a list
            for(auto& d: sh.ms.done){
                if(d.kind==2){ sh.wr_outstanding--; sh.last_drain=std::max(sh.last_drain,d.t); }
                else if(d.t<=t) engs[d.eng].on_done(d.kind,d.si,d.sg,t);
                else engs[d.eng].fetch_pending.push_back({d.t,d.kind,d.si,d.sg});
            }
            sh.ms.done.clear();
        }
        engs[0].step(t);
        engs[1].step(t);
        ts_vec_step(sh, engs, t);
        for(int e=0;e<2;e++) if(engs[e].active && engs[e].tile_done()) engs[e].finish_tile();
        t++;
    }
    for(int e=0;e<2;e++) retire_out[e]=engs[e].retire_all;
    last_drain_out=sh.last_drain;
}

// Single-tile wrapper (legacy path, private shared state threaded by caller)
struct TsEngState {
    long long t=0;
    long long bank_busy[2]={0,0};
    int rr_bank[2]={0,0};
    long long idle=0;
    long long port_busy=0;
    int last_read=1;
    bool started=false;
    TsShared sh;
    TsEngine eng;
    TsEngState(){ eng.eng=0; eng.sh=&sh; }
};
inline std::vector<long long> ts_run_tile(const TsTileIn& in, TsEngState& st, long long& last_drain_out){
    TsEngine& e=st.eng;
    e.idle_since=st.idle; e.port_busy=st.port_busy; e.last_read=st.last_read; e.started=st.started;
    e.load_tile(in, st.t);
    long long t=st.t; long long guard=0;
    while(!e.tile_done()){
        if(++guard>4000000) break;
        st.sh.ms.tick(t);
        if(!st.sh.ms.done.empty()){
            for(auto& d: st.sh.ms.done){
                if(d.kind==2){ st.sh.wr_outstanding--; st.sh.last_drain=std::max(st.sh.last_drain,d.t); }
                else if(d.t<=t) e.on_done(d.kind,d.si,d.sg,t);
                else e.fetch_pending.push_back({d.t,d.kind,d.si,d.sg});
            }
            st.sh.ms.done.clear();
        }
        e.step(t);
        ts_vec_step(st.sh, &e, t);
        t++;
    }
    std::vector<long long> r=e.retire;
    e.finish_tile();
    st.t=t; st.idle=e.idle_since; st.port_busy=e.port_busy; st.last_read=e.last_read; st.started=true;
    st.bank_busy[0]=st.sh.bank_busy[0]; st.bank_busy[1]=st.sh.bank_busy[1];
    st.rr_bank[0]=st.sh.rr_bank[0]; st.rr_bank[1]=st.sh.rr_bank[1];
    last_drain_out = (!in.direct)? st.sh.last_drain : (r.empty()?0:r.back());
    return r;
}
