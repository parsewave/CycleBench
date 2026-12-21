#include "device_vp.h"
#include <algorithm>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <utility>

namespace {
using u32 = uint32_t;
constexpr long long INF64 = (1LL<<50);

u32 crc32_bytes(const uint8_t* p, size_t n) {
    u32 crc = 0xFFFFFFFFu;
    for (size_t i=0;i<n;++i) {
        crc ^= p[i];
        for (int k=0;k<8;++k) {
            u32 mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}
int clz32(u32 x){ int n=0; for(int i=31;i>=0;--i){ if(x>>i & 1u) break; ++n;} return n; }
int bitlen32(u32 x){ return x?32-clz32(x):0; }
// divider iterations (radix-4 early out), service = iterations+3
int div_service(u32 a, u32 b){
    if(b==0 || a==0 || a<b) return 3;
    int la=bitlen32(a), lb=bitlen32(b);
    int qbits = la-lb+1;
    int iters = (qbits+1)/2;
    return iters+3;
}

enum OpKind { K_BASIC, K_COMPLEX, K_DIV, K_LOAD, K_STORE, K_FENCE, K_LR, K_SC, K_CTRL };
struct Instr {
    bool valid=false;
    u32 pc=0, word=0;
    int op=0;
    OpKind kind=K_BASIC;
    int dest=-1; // architectural dest reg or -1
    int src1=-1, src2=-1;
    u32 src1_val=0, src2_val=0;
    int32_t imm=0; u32 uimm=0; u32 target=0;
    long long seq=0;
    long long stage_end=-1; // last cycle in current stage
    long long ready_cycle=INF64; // first cycle a consumer can be in X using dest
    bool result_valid=false; u32 result=0;
    u32 actual_next=0; u32 pred_next=0;
    bool is_control=false; int ctrl_type=0; //0 cond 1 jmp 2 call 3 ret
    bool pred_taken=false; bool actual_taken=false;
    // predictor snapshot / indices
    uint8_t snap_ghr=0; std::array<uint16_t,4> snap_ras{}; int snap_ras_top=0, snap_ras_depth=0;
    int idx_bim=0, idx_gshare=0, idx_chooser=0; bool pred_bim=false, pred_gshare=false;
    long long x_cycle=-1, s4_cycle=-1;
    // memory
    u32 eff_addr=0; int mem_size=4; u32 store_data=0;
    int mem_state=0; //0 none 1 waiting drain-before-access 2 waiting drain-conflict(load) 3 active/computed 4 waiting buffer space 5 fence waiting
    long long req_id=-1;
    long long lr_epoch=0; bool div_pending=false; bool div_granted=false; int div_svc=0; long long div_eligible=0;
};
struct StoreEntry { u32 addr=0; u32 data=0; uint8_t mask=0; long long gseq=0; };
struct CacheLine { bool valid=false; u32 line=0; int state=0; int rrpv=3; bool prefetched=false; }; // state 1=S 2=E 3=M
struct L2Line { bool valid=false; u32 line=0; bool dirty=false; int rrpv=3; };

struct Event {
    int type=0; //0 load complete(hit/fill) 1 drain complete 2 invalidate 3 sc-upgrade complete 4 sc apply
    int core=0; long long seq=0; u32 line=0; u32 addr=0;
    bool l2_install=false; u32 l2_victim_line=0; bool l2_victim_valid=false; bool l2_victim_dirty=false;
    bool is_lr=false; bool downgrade_only=false; long long req_id=-1; int grant_state=1; int src_core=-1;
};
struct PendingReq { long long id=0; int core=0; u32 line=0; long long end=0; int kind=0; }; //0 read 1 exclusive

struct Simulator {
    const std::array<std::array<u32,1024>,3>& imem;
    const std::array<u32,3>& imem_len;
    u32 target_n; u32 cap;
    // outputs
    std::vector<DeviceVp::Record> records_out;
    std::array<u32,3> totals{};
    u32 mem_crc=0; bool timeout=false; bool fault=false;

    std::array<uint8_t,65536> coherent{};

    struct Core {
        std::array<u32,16> regs{};
        u32 fetch_pc=0;
        std::optional<Instr> F,D,X,S4,W;
        long long retired=0; long long last_ckpt=0; bool done=false; long long done_time=0;
        long long next_seq=1;
        // predictor
        uint8_t ghr=0; std::array<uint8_t,64> bim; std::array<uint8_t,256> gshare; std::array<uint8_t,64> chooser;
        struct BTB { bool valid=false; u32 tag=0; u32 target=0; int type=0; };
        std::array<BTB,16> btb{};
        std::array<uint16_t,4> ras{}; int ras_top=0; int ras_depth=0;
        // caches / store buffer
        std::array<std::array<CacheLine,4>,16> l1{};
        std::deque<StoreEntry> sbuf;
        bool drain_active=false; long long drain_finish=-1;
        bool res_valid=false; u32 res_line=0;
        int sc_fail_count=0; long long lr_not_before=-1; int starve=0;
        long long victim_busy_until=-1;
        // stride trainer bookkeeping (prefetch off for now)
        bool have_last_miss=false; u32 last_miss_line=0;
        struct Stream { bool valid=false; u32 last_line=0; int stride=0; int conf=0; int age=0; };
        std::array<Stream,4> streams{};
        long long pref_issued=0, pref_used=0;
        Core(){ bim.fill(1); gshare.fill(1); chooser.fill(2); }
    };
    std::array<Core,3> cores;
    std::array<std::array<L2Line,4>,64> l2{};
    std::array<long long,4096> line_epoch{};
    // DRAM
    std::array<int,4> bank_open_row{-1,-1,-1,-1};
    std::array<long long,4> bank_next_start{0,0,0,0};
    std::array<long long,4> bank_next_token{128,256,384,512};
    std::array<long long,4> bank_refresh_since{-1,-1,-1,-1};
    std::array<int,4> bank_refresh_debt{0,0,0,0};
    long long dram_cmd_next_start=0;
    long long resp_bus_free=0; // first free cycle for 4-cycle response slot
    std::map<long long, std::vector<Event>> events;
    std::vector<PendingReq> pending;
    int lease_owner=-1; u32 lease_line=0; long long lease_until=-1;
    bool lease_active_for(int c,u32 line,long long t){ return lease_owner>=0 && lease_owner!=c && lease_line==line && t<=lease_until; }
    long long next_req_id=1; long long global_store_seq=1; long long event_seq=0;
    // divider
    long long div_free_start=0; int div_cursor=1; std::array<long long,3> div_balance{0,0,0};
    bool div_busy=false; long long div_busy_end=-1; int div_owner_core=-1; long long div_owner_seq=-1;
    long long now=0;

    Simulator(const std::array<std::array<u32,1024>,3>& im, const std::array<u32,3>& ln,
              const std::array<uint8_t,65536>& init, u32 n, u32 c)
        : imem(im), imem_len(ln), target_n(n), cap(c), coherent(init) {}

    // ---------- cache helpers ----------
    int l1_find(int c, u32 line){
        int set = (int)(line & 15u);
        for(int w=0;w<4;++w) if(cores[c].l1[set][w].valid && cores[c].l1[set][w].line==line) return w;
        return -1;
    }
    int l1_victim(int c, u32 line){
        int set=(int)(line&15u);
        auto &ways=cores[c].l1[set];
        for(int w=0;w<4;++w) if(!ways[w].valid) return w;
        while(true){
            for(int w=0;w<4;++w) if(ways[w].rrpv>=3) return w;
            for(int w=0;w<4;++w) ways[w].rrpv=std::min(3,ways[w].rrpv+1);
        }
    }
    void l1_evict_way(int c,int set,int w){
        auto &ln=cores[c].l1[set][w];
        if(!ln.valid) return;
        if(cores[c].res_valid && cores[c].res_line==ln.line) cores[c].res_valid=false;
        if(ln.state==3){
            // write back to L2: mark dirty there
            int s2=(int)(ln.line&63u);
            for(int i=0;i<4;++i) if(l2[s2][i].valid && l2[s2][i].line==ln.line) l2[s2][i].dirty=true;
            cores[c].victim_busy_until = now+8;
        }
        ln.valid=false; ln.state=0;
    }
    void l1_install(int c,u32 line,int state,bool prefetched=false){
        int set=(int)(line&15u);
        int w=l1_find(c,line);
        if(w<0){ w=l1_victim(c,line); l1_evict_way(c,set,w); }
        auto &ln=cores[c].l1[set][w];
        ln.valid=true; ln.line=line; ln.state=state; ln.rrpv = prefetched?3:2; ln.prefetched=prefetched;
    }
    int l2_find(u32 line){
        int set=(int)(line&63u);
        for(int w=0;w<4;++w) if(l2[set][w].valid && l2[set][w].line==line) return w;
        return -1;
    }
    int l2_victim(u32 line,L2Line &out){
        int set=(int)(line&63u);
        auto &ways=l2[set];
        for(int w=0;w<4;++w) if(!ways[w].valid){ out=ways[w]; return w; }
        while(true){
            for(int w=0;w<4;++w) if(ways[w].rrpv>=3){ out=ways[w]; return w; }
            for(int w=0;w<4;++w) ways[w].rrpv=std::min(3,ways[w].rrpv+1);
        }
    }
    void dram_writeback(u32 line, long long at){
        u32 addr=line<<4; int bank=(int)((addr>>4)&3u); int row=(int)((addr>>10)&63u);
        long long start=std::max({at, dram_cmd_next_start, bank_next_start[bank]});
        dram_cmd_next_start=start+4; bank_next_start[bank]=start+9; bank_open_row[bank]=row;
    }
    void l2_install_apply(const Event& e){
        u32 line=e.line; int set=(int)(line&63u);
        if(l2_find(line)>=0){ int w=l2_find(line); l2[set][w].rrpv=0; return; }
        L2Line victim; int w=l2_victim(line,victim);
        if(victim.valid){
            // inclusive eviction: invalidate private copies
            for(int c=0;c<3;++c){ int ww=l1_find(c,victim.line); if(ww>=0) l1_evict_way(c,(int)(victim.line&15u),ww); if(cores[c].res_valid&&cores[c].res_line==victim.line) cores[c].res_valid=false; }
            if(victim.dirty) dram_writeback(victim.line, now);
        }
        auto &nl=l2[set][w]; nl.valid=true; nl.line=line; nl.dirty=false; nl.rrpv=2;
    }
    int sharer_mask(u32 line){
        int m=0; for(int c=0;c<3;++c) if(l1_find(c,line)>=0) m|=1<<c; return m;
    }
    int owner_m(u32 line){
        for(int c=0;c<3;++c){ int w=l1_find(c,line); if(w>=0 && cores[c].l1[line&15u][w].state==3) return c; } return -1;
    }
    int owner_excl(u32 line,int except_core){
        for(int c=0;c<3;++c){ if(c==except_core) continue; int w=l1_find(c,line); if(w>=0 && cores[c].l1[line&15u][w].state>=2) return c; } return -1;
    }
    void downgrade_others(u32 line,int except_core){
        for(int c=0;c<3;++c){ if(c==except_core) continue; int w=l1_find(c,line); if(w>=0 && cores[c].l1[line&15u][w].state>=2) cores[c].l1[line&15u][w].state=1; }
    }
    void invalidate_others(u32 line,int except_core){ line_epoch[line&4095u]++;
        for(int c=0;c<3;++c){ if(c==except_core) continue; if(lease_owner==c && lease_line==line && now<=lease_until) continue; if(cores[c].res_valid&&cores[c].res_line==line) cores[c].starve=std::min(15,cores[c].starve+1); int w=l1_find(c,line); if(w>=0) l1_evict_way(c,(int)(line&15u),w); if(cores[c].res_valid&&cores[c].res_line==line) cores[c].res_valid=false; }
    }
    // ---------- memory requests ----------
    long long apply_resp_bus(long long end){
        long long slot_start=end-3;
        if(slot_start<resp_bus_free) end += (resp_bus_free-slot_start);
        resp_bus_free=end+1;
        return end;
    }
    // Returns completion (stage_end) cycle. Schedules fill event of given type for requester.
    long long issue_mem_request(int core,u32 line,int kind,long long issue,Event base_ev){
        long long latest_pending=-1; long long leader_end=-1; int npending=0; int latest_kind=-1;
        for(auto &p:pending) if(p.line==line){ if(p.end>=latest_pending){ latest_pending=p.end; latest_kind=p.kind; } if(leader_end<0||p.end<leader_end) leader_end=p.end; npending++; }
        bool l2hit = l2_find(line)>=0;
        // owner_m removed
        int sharers = sharer_mask(line);
        long long end;
        bool need_l2_install=false;
        if(latest_pending>=issue){
            if(kind==1) end = std::max(issue+11, latest_pending+9);
            else end = std::max(issue+11, leader_end+9+4*(long long)std::max(0,npending-1));
            end = apply_resp_bus(end);
            if(kind==1 && latest_kind!=1) end+=1;
            // after pending completes, L2 will be present
            need_l2_install=false;
            if(kind==1){
                for(int c=0;c<3;++c) if(c!=core){
                    Event iv; iv.type=2; iv.core=c; iv.line=line; if(base_ev.type==3) iv.src_core=core; events[end-4].push_back(iv);
                }
            }
        } else if(l2hit){
            int w=l2_find(line); l2[line&63u][w].rrpv=0;
            end = issue+11;
            int oe = owner_excl(line,core);
            if(kind==0 && oe>=0){
                Event iv; iv.type=2; iv.core=oe; iv.line=line; iv.downgrade_only=true; events[issue+5].push_back(iv);
                end += 5;
            }
            if(kind==1){
                bool any_sharer=false;
                for(int c=0;c<3;++c) if(c!=core && (sharers>>c&1)){
                    Event iv; iv.type=2; iv.core=c; iv.line=line; if(base_ev.type==3) iv.src_core=core; events[issue+5].push_back(iv); any_sharer=true;
                }
                if(any_sharer) end += 5;
            }
            end = apply_resp_bus(end);
        } else {
            need_l2_install=true;
            u32 addr=line<<4; int bank=(int)((addr>>4)&3u); int row=(int)((addr>>10)&63u);
            // Command timeline: earliest bank command is issue+8; abstract end offsets from command below.
            long long arrival=issue+8;
            long long cmd=std::max({arrival, dram_cmd_next_start-4, bank_next_start[bank]-4});
            if(cmd<arrival) cmd=arrival;
            while(bank_next_token[bank]<=cmd){
                if(bank_refresh_since[bank]<0) bank_refresh_since[bank]=bank_next_token[bank];
                bank_refresh_debt[bank]++;
                bank_next_token[bank]+=512;
            }
            if(bank_refresh_since[bank]>=0){
                long long bank_idle = bank_next_start[bank]-4;
                long long rstart=std::max(bank_refresh_since[bank], bank_idle);
                bool queued_before = arrival < rstart;
                if(!queued_before || bank_refresh_debt[bank]>=4){
                    long long rend=rstart+((bank_open_row[bank]>=0)?18:13);
                    if(cmd<rend) cmd=rend;
                    bank_open_row[bank]=-1;
                    bank_refresh_since[bank]=-1; bank_refresh_debt[bank]=0;
                    bank_next_start[bank]=rend+4;
                }
            }
            int lat = (bank_open_row[bank]==row)?12:(bank_open_row[bank]<0?17:22);
            end = cmd+lat;
            dram_cmd_next_start=cmd+4+4; bank_next_start[bank]=cmd+((lat==12)?4:9)+4; bank_open_row[bank]=row;
            if(kind==1){
                for(int c=0;c<3;++c) if(c!=core && (sharers>>c&1)){
                    Event iv; iv.type=2; iv.core=c; iv.line=line; if(base_ev.type==3) iv.src_core=core; events[issue+5].push_back(iv);
                }
            }
        }
        { long long ph=((issue%64)+64)%64; if(ph==60) end+=2; else if(ph==61) end+=1; }
        if(base_ev.type==3 && !(latest_pending>=issue)) end+=1;
        long long rid=next_req_id++;
        pending.push_back(PendingReq{rid,core,line,end,base_ev.type==5?2:kind});
        Event ev=base_ev; ev.line=line; ev.core=core; ev.req_id=rid; ev.l2_install=need_l2_install;
        events[end].push_back(ev);
        return end;
    }
    // ---------- decode ----------
    static void decode_fields(Instr& in){
        u32 w=in.word; in.op=(int)((w>>26)&63u);
        int d=(int)((w>>22)&15u), a=(int)((w>>18)&15u), b=(int)((w>>14)&15u);
        u32 imm12=w&4095u; in.imm = (imm12&2048u)? (int32_t)imm12-4096 : (int32_t)imm12;
        in.uimm=w&65535u; in.target=w&1023u;
        int op=in.op;
        if(op<=11){ in.dest=d; in.src1=a; in.src2=b; in.kind=(op>=6&&op<=9)?K_COMPLEX:((op==10||op==11)?K_DIV:K_BASIC); }
        else if(op==12){ in.dest=d; in.src1=a; in.kind=K_BASIC; }
        else if(op==13||op==14){ in.dest=d; in.src1=a; in.kind=K_LOAD; in.mem_size=(op==13?4:2); }
        else if(op==15){ in.dest=d; in.src1=a; in.kind=K_LR; in.mem_size=4; }
        else if(op==16){ in.dest=d; in.kind=K_BASIC; }
        else if(op==17||op==18){ in.src1=a; in.src2=d; in.dest=-1; in.kind=K_STORE; in.mem_size=(op==17?4:2); }
        else if(op==19){ in.kind=K_FENCE; }
        else if(op==20){ in.dest=d; in.src1=a; in.src2=b; in.kind=K_SC; in.mem_size=4; }
        else if(op>=21&&op<=23){ in.src1=d; in.src2=a; in.kind=K_CTRL; in.is_control=true; in.ctrl_type=0; }
        else if(op==24){ in.kind=K_CTRL; in.is_control=true; in.ctrl_type=1; }
        else if(op==25){ in.kind=K_CTRL; in.is_control=true; in.ctrl_type=2; in.dest=14; }
        else if(op==26){ in.kind=K_CTRL; in.is_control=true; in.ctrl_type=3; in.src1=14; }
        else { in.kind=K_BASIC; in.dest=d; in.src1=a; in.src2=b; }
    }
    u32 read_reg(int c,int r,const Instr* self_seq_hint){
        (void)self_seq_hint;
        if(r==0) return 0;
        if(r==15) return (u32)c;
        auto &core=cores[c];
        // youngest older in-flight first: S4 then W
        if(core.S4 && core.S4->dest==r && core.S4->result_valid) return core.S4->result;
        if(core.W && core.W->dest==r && core.W->result_valid) return core.W->result;
        return core.regs[r];
    }
    // Find youngest older producer of r among X,S4,W; return ready cycle or -1 if none/arch.
    long long producer_ready(int c,int r){
        if(r<=0||r==15) return -1;
        auto &core=cores[c];
        // X is younger than S4/W? At D->X evaluation, X slot will have been vacated or blocks. Check S4 then W (youngest first)
        if(core.S4 && core.S4->dest==r) return core.S4->ready_cycle;
        if(core.W && core.W->dest==r) return core.W->ready_cycle;
        if(core.X && core.X->dest==r) return core.X->ready_cycle;
        return -1;
    }
    static u32 exec_basic(const Instr& in,u32 x,u32 y){
        switch(in.op){
            case 0: return x+y; case 1: return x-y; case 2: return x&y; case 3: return x|y; case 4: return x^y;
            case 5: return ((int32_t)x<(int32_t)y)?1u:0u;
            case 6: return (x<<2)+y;
            case 7: { u32 r=(x>>7)|(x<<25); return r^y; }
            case 8: return (x&65535u)*(y&65535u);
            case 9: return x >> (y&31u);
            case 10: return y? x/y : 0xFFFFFFFFu;
            case 11: return y? x%y : x;
            case 12: return x + (u32)in.imm;
            case 16: return in.uimm<<16;
            default: return 0;
        }
    }
    // ---------- fetch / prediction ----------
    void ras_push(Core& core,u32 v){
        core.ras_top=(core.ras_top+1)&3; // design guess: top points to last pushed after inc? manage with depth below
        core.ras[core.ras_top]=(uint16_t)v;
        if(core.ras_depth<4) core.ras_depth++;
    }
    // We'll maintain ras as circular stack where ras_top indexes next free slot; simpler: use vector-like semantics in array with depth and base rotation not observable except overflow eviction.
    // For snapshot correctness the exact internal representation only matters via top element ordering; use helper functions based on a small deque encoded in ras + top.
    // NOTE ras_push above overwritten by methods below not used.
    void fetch_instr(int c,long long t){
        auto &core=cores[c];
        Instr in; in.valid=true; in.pc=core.fetch_pc; in.word=imem[c][in.pc&1023u]; in.seq=core.next_seq++;
        decode_fields(in);
        in.stage_end=t;
        // default sequential
        in.pred_next=(in.pc+1)&1023u;
        in.snap_ghr=core.ghr; in.snap_ras=core.ras; in.snap_ras_top=core.ras_top; in.snap_ras_depth=core.ras_depth;
        if(in.is_control){
            int bidx=(int)(in.pc&15u); auto &bt=core.btb[bidx];
            bool hit = bt.valid && bt.tag==((in.pc>>4)&63u);
            if(in.ctrl_type==0){
                in.idx_bim=(int)(in.pc&63u);
                in.idx_gshare=(int)((in.pc&255u)^core.ghr);
                in.idx_chooser=(int)(core.ghr&63u);
                in.pred_bim = core.bim[in.idx_bim]>=2;
                in.pred_gshare = core.gshare[in.idx_gshare]>=2;
                bool use_g = core.chooser[in.idx_chooser]>=2;
                in.pred_taken = use_g? in.pred_gshare : in.pred_bim;
                if(hit && bt.type==0){
                    if(in.pred_taken) in.pred_next=bt.target;
                    core.ghr=(uint8_t)(((core.ghr<<1)|(in.pred_taken?1:0))&255);
                } else in.pred_taken=false;
            } else if(in.ctrl_type==1){
                in.pred_taken=true;
                if(hit && bt.type==1) in.pred_next=bt.target;
            } else if(in.ctrl_type==2){
                in.pred_taken=true;
                if(hit && bt.type==2){
                    in.pred_next=bt.target;
                    core.ras_top = (core.ras_depth==0?0:((core.ras_top+1)&3));
                    core.ras[core.ras_top]=(uint16_t)((in.pc+1)&1023u);
                    if(core.ras_depth<4) core.ras_depth++;
                }
            } else {
                in.pred_taken=true;
                if(hit && bt.type==3){
                    if(core.ras_depth>0){ in.pred_next=core.ras[core.ras_top]; core.ras_depth--; core.ras_top=(core.ras_top+3)&3; }
                    else in.pred_next=bt.target;
                }
            }
        }
        core.fetch_pc=in.pred_next;
        core.F=in;
    }
    // end-of-X-cycle resolution/training
    void resolve_control(int c, Instr &in){
        auto &core=cores[c];
        if(in.ctrl_type==0){
            auto sat=[&](uint8_t &ctr,bool taken){ if(taken){ if(ctr<3) ctr++; } else { if(ctr>0) ctr--; } };
            sat(core.bim[in.idx_bim], in.actual_taken);
            sat(core.gshare[in.idx_gshare], in.actual_taken);
            if(in.pred_bim!=in.pred_gshare){
                bool gcorrect = in.pred_gshare==in.actual_taken;
                auto &ch=core.chooser[in.idx_chooser];
                if(gcorrect){ if(ch<3) ch++; } else { if(ch>0) ch--; }
            }
        }
        // BTB update
        {
            int bidx=(int)(in.pc&15u); auto &bt=core.btb[bidx];
            bt.valid=true; bt.tag=(in.pc>>4)&63u; bt.type=in.ctrl_type;
            if(in.ctrl_type==3) bt.target=in.actual_next; else bt.target=in.target;
        }
        if(in.pred_next!=in.actual_next){
            // flush F/D, rollback
            core.F.reset(); core.D.reset();
            core.ghr=in.snap_ghr; core.ras=in.snap_ras; core.ras_top=in.snap_ras_top; core.ras_depth=in.snap_ras_depth;
            if(in.ctrl_type==0) core.ghr=(uint8_t)(((core.ghr<<1)|(in.actual_taken?1:0))&255);
            else if(in.ctrl_type==2){
                core.ras_top = (core.ras_depth==0?0:((core.ras_top+1)&3));
                core.ras[core.ras_top]=(uint16_t)((in.pc+1)&1023u);
                if(core.ras_depth<4) core.ras_depth++;
            } else if(in.ctrl_type==3){
                if(core.ras_depth>0){ core.ras_depth--; core.ras_top=(core.ras_top+3)&3; }
            }
            core.fetch_pc=in.actual_next;
        }
    }
    // ---------- X entry ----------
    void enter_x(int c, Instr& in,long long t){
        in.x_cycle=t;
        u32 x=0,y=0;
        if(in.src1>=0) x=read_reg(c,in.src1,&in);
        if(in.src2>=0) y=read_reg(c,in.src2,&in);
        in.src1_val=x; in.src2_val=y;
        in.actual_next=(in.pc+1)&1023u;
        if(in.kind==K_BASIC){ in.result=exec_basic(in,x,y); in.result_valid=(in.dest>=0); in.ready_cycle=t+1; in.stage_end=t; }
        else if(in.kind==K_COMPLEX){ in.result=exec_basic(in,x,y); in.result_valid=(in.dest>=0); in.ready_cycle=INF64; in.stage_end=t; }
        else if(in.kind==K_DIV){ in.result=exec_basic(in,x,y); in.result_valid=(in.dest>=0); in.div_svc=div_service(x,y); in.div_pending=true; in.div_eligible=t; if(cores[c].S4 && cores[c].S4->kind==K_DIV) in.div_eligible=std::max(t,cores[c].S4->stage_end-1); in.ready_cycle=INF64; in.stage_end=INF64; }
        else if(in.kind==K_CTRL){
            in.stage_end=t;
            if(in.ctrl_type==0){
                bool taken=false;
                if(in.op==21) taken=(x==y); else if(in.op==22) taken=(x!=y); else taken=(x<y);
                in.actual_taken=taken; if(taken) in.actual_next=in.target;
            } else if(in.ctrl_type==1){ in.actual_taken=true; in.actual_next=in.target; }
            else if(in.ctrl_type==2){ in.actual_taken=true; in.actual_next=in.target; in.result=(in.pc+1)&1023u; in.result_valid=true; in.ready_cycle=t+1; }
            else { in.actual_taken=true; in.actual_next=x&1023u; }
        } else {
            // memory class: compute address (src1=base). SC: src2=data, store: src2=data (encoded in src2), load: none
            u32 base=x;
            u32 ea = base + (u32)in.imm;
            if(in.mem_size==4) ea &= 0xFFFCu; else ea &= 0xFFFEu;
            in.eff_addr=ea;
            in.store_data=y;
            in.stage_end=t; // X one cycle
            in.ready_cycle=INF64;
        }
    }
    // ---------- S4 entry ----------
    bool sbuf_conflict_line(int c,u32 line,int &covering){
        covering=0; bool any=false;
        for(auto &e: cores[c].sbuf) if( (e.addr>>4)==line) any=true;
        return any;
    }
    // returns byte mask covered by store buffer for load addr/size and assembled data
    uint8_t forward_data(int c,const Instr& in,u32 &data){
        uint8_t covered=0; data=0;
        for(int b=0;b<in.mem_size;++b){
            u32 ba=in.eff_addr+b; bool found=false; uint8_t val=0;
            // youngest entry covering byte
            for(auto it=cores[c].sbuf.rbegin(); it!=cores[c].sbuf.rend(); ++it){
                // entry addr is aligned start, mask bits relative to its addr low 2 bits? store addr already masked aligned for size; use absolute byte compare
                for(int eb=0;eb<4;++eb) if(it->mask>>eb&1){ if(it->addr+ (u32)eb - (it->addr&3u) + (it->addr&3u) == ba){ /*placeholder*/ } }
                // simpler: entry covers bytes [addr, addr+size) encoded via mask over addr&3 .. we stored mask aligned to word
                u32 waddr=it->addr & ~3u;
                int off=(int)(ba - waddr);
                if(off>=0&&off<4&&(it->mask>>off&1)){ val=(uint8_t)(it->data>>(8*off)); found=true; break; }
            }
            if(found){ covered|=(uint8_t)(1<<b); data |= (u32)val<<(8*b); }
        }
        return covered;
    }
    void issue_prefetch(int c,u32 pline,long long t){
        pline&=4095u;
        if(l1_find(c,pline)>=0) return;
        for(auto &pr:pending){ if(pr.line==pline && pr.end>=t) return; if(pr.core==c && pr.kind==2 && pr.end>=t) return; }
        Event ev; ev.type=5; ev.addr=pline<<4;
        issue_mem_request(c,pline,0,t,ev);
        cores[c].pref_issued++;
    }
    void train_stream_prefetch(int c,u32 line,long long t){
        auto &core=cores[c];
        int match=-1;
        for(int i=0;i<4;++i){ auto &st=core.streams[i]; if(st.valid && st.stride!=0 && ((st.last_line + (u32)st.stride)&4095u)==line){ if(match<0 || st.age<core.streams[match].age) match=i; } }
        if(match>=0){
            auto &st=core.streams[match];
            if(st.conf<3) st.conf++;
            st.last_line=line;
            for(int i=0;i<4;++i) if(core.streams[i].valid && i!=match) core.streams[i].age++;
            st.age=0;
            if(st.conf>=1) issue_prefetch(c,(line+(u32)st.stride)&4095u,t);
        } else if(core.have_last_miss && line!=core.last_miss_line){
            int stride=(int)line-(int)core.last_miss_line;
            if(stride>=-4 && stride<=4 && stride!=0){
                int vic=-1;
                for(int i=0;i<4;++i) if(!core.streams[i].valid){ vic=i; break; }
                if(vic<0){ vic=0; for(int i=1;i<4;++i) if(core.streams[i].age>core.streams[vic].age) vic=i; }
                for(int i=0;i<4;++i) if(core.streams[i].valid) core.streams[i].age++;
                auto &st=core.streams[vic]; st.valid=true; st.last_line=line; st.stride=stride; st.conf=0; st.age=0;
            }
        }
        core.have_last_miss=true; core.last_miss_line=line;
    }
    void begin_load_access(int c, Instr& in,long long t,bool is_lr){
        if(is_lr) in.lr_epoch=line_epoch[(in.eff_addr>>4)&4095u];
        u32 line=in.eff_addr>>4;
        if(is_lr && cores[c].starve>=3 && (lease_owner<0 || lease_owner==c || t>lease_until)){ lease_owner=c; lease_line=line; lease_until=t+31; }
        u32 fwd=0; uint8_t covered=forward_data(c,in,fwd);
        uint8_t need = in.mem_size==4? (uint8_t)0xF:(uint8_t)0x3;
        if(covered==need){
            in.result=fwd; // will be marked at completion event; keep stored
            in.stage_end=t+2; in.ready_cycle=t+3; in.mem_state=3;
            Event ev; ev.type=0; ev.core=c; ev.seq=in.seq; ev.line=line; ev.addr=in.eff_addr; ev.is_lr=is_lr; ev.grant_state=-1; // -1 means forwarded, no install
            events[t+2].push_back(ev);
            in.req_id=-2;
            return;
        }
        int covdummy=0;
        if(sbuf_conflict_line(c,line,covdummy)){
            in.mem_state=2; in.stage_end=INF64; return;
        }
        // merge with an in-flight prefetch for this line (own core)
        for(auto &pr:pending){
            if(pr.core==c && pr.kind==2 && pr.line==line && pr.end>=t){
                long long end=std::max(t+2, pr.end);
                in.stage_end=end; in.ready_cycle=end+1; in.mem_state=3;
                Event ev; ev.type=0; ev.core=c; ev.seq=in.seq; ev.line=line; ev.addr=in.eff_addr; ev.is_lr=is_lr; ev.grant_state=0;
                events[end].push_back(ev);
                cores[c].pref_used++;
                return;
            }
        }
        int w=l1_find(c,line);
        if(w>=0){
            cores[c].l1[line&15u][w].rrpv=0; if(cores[c].l1[line&15u][w].prefetched){ cores[c].pref_used++; cores[c].l1[line&15u][w].prefetched=false; }
            in.stage_end=t+2; in.ready_cycle=t+3; in.mem_state=3;
            Event ev; ev.type=0; ev.core=c; ev.seq=in.seq; ev.line=line; ev.addr=in.eff_addr; ev.is_lr=is_lr; ev.grant_state=0; // hit
            events[t+2].push_back(ev);
        } else {
            Event ev; ev.type=0; ev.seq=in.seq; ev.addr=in.eff_addr; ev.is_lr=is_lr; ev.grant_state=1;
            long long end=issue_mem_request(c,line,0,t,ev);
            in.stage_end=end; in.ready_cycle=end+1; in.mem_state=3;
            if(!is_lr){ train_stream_prefetch(c,line,t); }
        }
    }
    void register_sc_outcome(int c,bool ok,long long fail_cycle){
        auto &core=cores[c];
        if(ok){ core.sc_fail_count=0; core.starve=0; if(lease_owner==c) lease_owner=-1; }
        else {
            core.sc_fail_count=std::min(15,core.sc_fail_count+1);
            long long dur=(1LL<<std::min(core.sc_fail_count,5));
            core.lr_not_before=fail_cycle+dur-1;
        }
    }
    void begin_sc_access(int c, Instr& in,long long t){
        u32 line=in.eff_addr>>4;
        auto &core=cores[c];
        if(lease_active_for(c,line,t)){
            in.result=1; in.result_valid=true; in.stage_end=t+3; in.ready_cycle=t+4; in.mem_state=3; register_sc_outcome(c,false,t+3); return;
        }
        bool peer_excl_pending=false;
        for(auto &pr:pending) if(pr.core!=c && pr.kind==1 && pr.line==line && pr.end>=t) peer_excl_pending=true;
        if(peer_excl_pending && !(lease_owner==c && lease_line==line && t<=lease_until)){
            in.result=1; in.result_valid=true; in.stage_end=t+3; in.ready_cycle=t+4; in.mem_state=3; register_sc_outcome(c,false,t+3); return;
        }
        if(!core.res_valid || core.res_line!=line){
            in.result=1; in.result_valid=true; in.stage_end=t+2; in.ready_cycle=t+3; in.mem_state=3; register_sc_outcome(c,false,t+2); return;
        }
        int w=l1_find(c,line);
        if(w<0){ in.result=1; in.result_valid=true; in.stage_end=t+2; in.ready_cycle=t+3; in.mem_state=3; register_sc_outcome(c,false,t+2); return; }
        int st=core.l1[line&15u][w].state;
        bool other_pending=false;
        for(auto &pr:pending) if(pr.core!=c && pr.line==line && pr.end>=t && pr.kind!=1) other_pending=true;
        if((st==2||st==3) && !other_pending && !peer_excl_pending){
            in.result=0; in.result_valid=true; in.stage_end=t+2; in.ready_cycle=t+3; in.mem_state=3;
            Event ev; ev.type=4; ev.core=c; ev.seq=in.seq; ev.line=line; ev.addr=in.eff_addr; events[t+2].push_back(ev);
        } else {
            // upgrade
            Event ev; ev.type=3; ev.seq=in.seq; ev.addr=in.eff_addr;
            long long end=issue_mem_request(c,line,1,t-1,ev);
            in.stage_end=end; in.ready_cycle=end+1; in.mem_state=3;
        }
    }
    void enter_s4(int c, Instr& in,long long t){
        in.s4_cycle=t;
        if(in.kind==K_COMPLEX){ in.stage_end=t; in.ready_cycle=t+1; return; }
        if(in.kind==K_DIV){ in.stage_end=t+in.div_svc; in.ready_cycle=t+in.div_svc; return; }
        if(in.kind==K_BASIC||in.kind==K_CTRL){ in.stage_end=t; return; }
        // memory kinds min 3 cycles handled by access begins
        if(in.kind==K_LOAD){ begin_load_access(c,in,t,false); return; }
        if(in.kind==K_LR){
            if(!cores[c].sbuf.empty()){ in.mem_state=1; in.stage_end=INF64; }
            else if(t<cores[c].lr_not_before){ in.mem_state=6; in.stage_end=INF64; }
            else begin_load_access(c,in,t,true);
            return;
        }
        if(in.kind==K_SC){
            if(!cores[c].sbuf.empty()){ in.mem_state=1; in.stage_end=INF64; }
            else begin_sc_access(c,in,t);
            return;
        }
        if(in.kind==K_STORE){
            if((int)cores[c].sbuf.size()>=6){ in.mem_state=4; in.stage_end=INF64; }
            else { in.mem_state=3; in.stage_end=t+2; }
            return;
        }
        if(in.kind==K_FENCE){
            if(!cores[c].sbuf.empty()||cores[c].drain_active){ in.mem_state=5; in.stage_end=INF64; }
            else { in.mem_state=3; in.stage_end=t+2; }
            return;
        }
    }
    // ---------- events ----------
    Instr* find_instr(int c,long long seq){
        auto &core=cores[c];
        if(core.S4&&core.S4->seq==seq) return &*core.S4;
        if(core.W&&core.W->seq==seq) return &*core.W;
        if(core.X&&core.X->seq==seq) return &*core.X;
        return nullptr;
    }
    u32 load_bytes(u32 addr,int size){
        u32 v=0; for(int b=0;b<size;++b) v|=(u32)coherent[(addr+b)&65535u]<<(8*b); return v;
    }
    void apply_store_bytes(u32 addr,u32 data,uint8_t mask){
        u32 waddr=addr&~3u;
        for(int b=0;b<4;++b) if(mask>>b&1) coherent[(waddr+b)&65535u]=(uint8_t)(data>>(8*b));
    }
    void process_event(const Event& e){
        // remove pending
        if(e.req_id>=0){ pending.erase(std::remove_if(pending.begin(),pending.end(),[&](const PendingReq&p){return p.id==e.req_id;}),pending.end()); }
        if(e.type==2){
            int c=e.core;
            if(e.src_core>=0 && !(cores[e.src_core].res_valid && cores[e.src_core].res_line==e.line)) return;
            if(e.src_core>=0 && lease_active_for(e.src_core,e.line,now)) return;
            if(!e.downgrade_only && lease_owner==c && lease_line==e.line && now<=lease_until) return;
            if(!e.downgrade_only && cores[c].res_valid && cores[c].res_line==e.line) cores[c].starve=std::min(15,cores[c].starve+1);
            int w=l1_find(c,e.line);
            if(w>=0){
                if(e.downgrade_only){ if(cores[c].l1[e.line&15u][w].state==3) cores[c].l1[e.line&15u][w].state=1; }
                else l1_evict_way(c,(int)(e.line&15u),w);
            }
            if(!e.downgrade_only && cores[c].res_valid && cores[c].res_line==e.line) cores[c].res_valid=false;
            return;
        }
        if(e.type==0){
            if(e.l2_install) l2_install_apply(e);
            Instr* in=find_instr(e.core,e.seq);
            if(e.is_lr && e.grant_state==0 && in && l1_find(e.core,e.line)<0){
                Event ev2=e; ev2.grant_state=1; ev2.l2_install=false;
                long long end=issue_mem_request(e.core,e.line,0,now,ev2);
                in->stage_end=end; in->ready_cycle=end+1;
                return;
            }
            if(e.grant_state==1){ // fill
                int sharers=sharer_mask(e.line);
                int grant = (sharers==0)?2:1;
                if(grant==1) downgrade_others(e.line,e.core);
                l1_install(e.core,e.line,grant,false);
            }
            if(in){
                if(e.grant_state==-1){ /* forwarded result preset */ in->result_valid=true; }
                else { in->result=load_bytes(in->eff_addr,in->mem_size); in->result_valid=true; }
                if(e.is_lr){ cores[e.core].res_valid=true; cores[e.core].res_line=e.line; if(cores[e.core].starve>=3 && (lease_owner<0 || lease_owner==e.core || now>lease_until)){ lease_owner=e.core; lease_line=e.line; lease_until=now+31; } }
            }
            return;
        }
        if(e.type==1){
            // drain complete for core: apply head store
            auto &core=cores[e.core];
            if(e.req_id<0){
                int w=l1_find(e.core,e.line);
                if(w<0 || core.l1[e.line&15u][w].state<2){
                    core.drain_active=false; core.drain_finish=now;
                    return;
                }
            } else {
                if(e.l2_install) l2_install_apply(e);
                invalidate_others(e.line,e.core);
            }
            if(!core.sbuf.empty()){
                auto entry=core.sbuf.front();
                // install/upgrade L1 if fill, or existing
                int w=l1_find(e.core,e.line);
                if(w<0) l1_install(e.core,e.line,3,false);
                else core.l1[e.line&15u][w].state=3;
                apply_store_bytes(entry.addr,entry.data,entry.mask);
                core.sbuf.pop_front();
                bool peer_excl_pending=false;
                for(auto &pr:pending) if(pr.core!=e.core && pr.line==e.line && pr.kind==1) peer_excl_pending=true;
                if(!core.sbuf.empty() && (core.sbuf.front().addr>>4)==e.line && (e.req_id>=0 || !peer_excl_pending)){
                    int w2=l1_find(e.core,e.line);
                    if(w2>=0 && core.l1[e.line&15u][w2].state>=2){
                        Event nx; nx.type=1; nx.core=e.core; nx.line=e.line; events[now+1].push_back(nx);
                        core.drain_active=true; core.drain_finish=now+1;
                        return;
                    }
                }
            } else if(e.req_id>=0 && l1_find(e.core,e.line)<0){
                l1_install(e.core,e.line,2,false);
            }
            core.drain_active=false; core.drain_finish=now;
            return;
        }
        if(e.type==3){
            // SC upgrade complete
            Instr* in=find_instr(e.core,e.seq);
            auto &core=cores[e.core];
            bool ok = core.res_valid && core.res_line==e.line && !lease_active_for(e.core,e.line,now);
            register_sc_outcome(e.core,ok,now);
            if(in){ in->result= ok?0:1; in->result_valid=true; }
            if(ok){
                invalidate_others(e.line,e.core);
                int w=l1_find(e.core,e.line); if(w>=0) core.l1[e.line&15u][w].state=3; else l1_install(e.core,e.line,3,false);
                if(in) apply_store_bytes(in->eff_addr,in->store_data,0xF);
                core.res_valid=false;
                for(int c=0;c<3;++c) if(c!=e.core&&cores[c].res_valid&&cores[c].res_line==e.line) cores[c].res_valid=false;
            }
            return;
        }
        if(e.type==4){
            Instr* in=find_instr(e.core,e.seq);
            auto &core=cores[e.core];
            int w=l1_find(e.core,e.line);
            bool ok = core.res_valid && core.res_line==e.line && w>=0 && core.l1[e.line&15u][w].state>=2 && !lease_active_for(e.core,e.line,now);
            register_sc_outcome(e.core,ok,now);
            if(in){ in->result= ok?0:1; in->result_valid=true; }
            if(ok){
                core.l1[e.line&15u][w].state=3;
                if(in) apply_store_bytes(in->eff_addr,in->store_data,0xF);
                core.res_valid=false;
                for(int c=0;c<3;++c) if(c!=e.core&&cores[c].res_valid&&cores[c].res_line==e.line){ cores[c].starve=std::min(15,cores[c].starve+1); cores[c].res_valid=false; }
            }
            return;
        }
        if(e.type==5){
            if(e.l2_install) l2_install_apply(e);
            downgrade_others(e.line,e.core);
            if(l1_find(e.core,e.line)<0) l1_install(e.core,e.line,1,true);
            return;
        }
    }
    // re-evaluate S4 waiting instructions at end of cycle t (after events)
    void reeval_waiting(int c,long long t){
        auto &core=cores[c]; if(!core.S4) return; Instr &in=*core.S4;
        if(in.mem_state==6){ // LR backoff wait
            if(t+1>=core.lr_not_before && core.sbuf.empty() && !core.drain_active){
                in.mem_state=3;
                begin_load_access(c,in,std::max(t+1,core.lr_not_before),true);
                if(in.stage_end<in.s4_cycle+2) in.stage_end=in.s4_cycle+2;
            }
        } else if(in.mem_state==5){ // fence
            if(core.sbuf.empty()&&!core.drain_active){ in.stage_end=std::max(t,in.s4_cycle+2); in.mem_state=3; }
        } else if(in.mem_state==4){ // store space
            if((int)core.sbuf.size()<6){ in.stage_end=std::max(t,in.s4_cycle+2); in.mem_state=3; }
        } else if(in.mem_state==2){ // load conflict
            u32 line=in.eff_addr>>4; int d=0;
            if(!sbuf_conflict_line(c,line,d)){
                // access now; if hit, complete at max(t, start+2)
                u32 fwd=0; (void)fwd;
                int w=l1_find(c,line);
                if(w>=0){
                    long long end=std::max(t,in.s4_cycle+2);
                    in.stage_end=end; in.ready_cycle=end+1; in.mem_state=3;
                    Event ev; ev.type=0; ev.core=c; ev.seq=in.seq; ev.line=line; ev.addr=in.eff_addr; ev.is_lr=(in.kind==K_LR); ev.grant_state=0;
                    if(end==t){ process_event(ev); } else events[end].push_back(ev);
                } else {
                    // treat as new access at t+1
                    in.mem_state=3;
                    Event ev; ev.type=0; ev.seq=in.seq; ev.addr=in.eff_addr; ev.is_lr=(in.kind==K_LR); ev.grant_state=1;
                    long long end=issue_mem_request(c,line,0,t+1,ev);
                    in.stage_end=end; in.ready_cycle=end+1;
                }
            }
        } else if(in.mem_state==1){ // LR/SC wait drain-all before access
            if(core.sbuf.empty()&&!core.drain_active){
                in.mem_state=3;
                if(in.kind==K_LR){
                    begin_load_access(c,in,t-2,true);
                    if(in.mem_state==3 && in.stage_end<=t){
                        auto eit=events.find(in.stage_end);
                        if(eit!=events.end()){ auto evs=eit->second; events.erase(eit); for(auto &e:evs) process_event(e); }
                    }
                }
                else if(in.kind==K_SC) begin_sc_access(c,in,t+1);
                // begin_* for load conflict may set state2 but buffer empty so no
                if(in.stage_end<in.s4_cycle+2) in.stage_end=in.s4_cycle+2;
            }
        }
    }
    // ---------- drain ----------
    void start_drains(long long t){
        for(int c=0;c<3;++c){
            auto &core=cores[c];
            if(core.drain_active||core.sbuf.empty()) continue;
            auto &head=core.sbuf.front(); u32 line=head.addr>>4;
            if(lease_active_for(c,line,t)) continue;
            int w=l1_find(c,line);
            if(w>=0 && core.l1[line&15u][w].state>=2){
                bool snoop_block=false;
                for(auto &pr:pending) if(pr.core!=c && pr.line==line && pr.kind==1 && pr.end==t+7) snoop_block=true;
                if(snoop_block) continue;
            }
            core.drain_active=true;
            if(w>=0 && (core.l1[line&15u][w].state==2||core.l1[line&15u][w].state==3)){
                core.l1[line&15u][w].rrpv=0;
                Event ev; ev.type=1; ev.core=c; ev.line=line; events[t+1].push_back(ev); core.drain_finish=t+1;
            } else {
                Event ev; ev.type=1;
                long long end=issue_mem_request(c,line,1,t-1,ev);
                core.drain_finish=end;
            }
        }
    }
    // ---------- retire ----------
    void do_retire(int c,long long t){
        auto &core=cores[c]; Instr in=*core.W; core.W.reset();
        if(in.dest>=1&&in.dest<=14&&in.result_valid) core.regs[in.dest]=in.result;
        core.retired++;
        if(core.retired%128==0){
            // digest over r1..r14 and next pc
            uint8_t buf[60]; int pos=0;
            auto put=[&](u32 v){ for(int b=0;b<4;++b) buf[pos++]=(uint8_t)(v>>(8*b)); };
            for(int r=1;r<=14;++r) put(core.regs[r]);
            put(in.actual_next&1023u);
            u32 dig=crc32_bytes(buf,60);
            DeviceVp::Record rec; rec.core=(u32)c; rec.idx=(u32)(core.retired/128-1); rec.dt=(u32)(t-core.last_ckpt); rec.digest=dig;
            records_out.push_back(rec); core.last_ckpt=t;
        }
        if(core.retired==(long long)target_n){
            core.done=true; core.done_time=t; totals[c]=(u32)t;
            // clear younger pipeline
            core.F.reset(); core.D.reset(); core.X.reset(); core.S4.reset();
        }
    }
    void run(){
        for(int c=0;c<3;++c){ cores[c].regs.fill(0); }
        long long t=0;
        for(;;){
            now=t;
            if(t>(long long)cap){ timeout=true; break; }
            // ---- start of cycle moves ----
            for(int c=0;c<3;++c){
                auto &core=cores[c];
                if(core.done) continue;
                // retire W ended at t-1
                if(core.W && core.W->stage_end < t) do_retire(c,t);
                if(core.done) continue;
                // S4 -> W
                if(core.S4 && !core.W && core.S4->stage_end < t){
                    Instr in=*core.S4; core.S4.reset();
                    if(in.kind==K_STORE){
                        StoreEntry e; e.addr=in.eff_addr; e.gseq=global_store_seq++;
                        if(in.mem_size==4){ e.data=in.store_data; e.mask=0xF; }
                        else { int off=(int)(in.eff_addr&2u); e.data=(in.store_data&65535u)<<(8*off); e.mask=(uint8_t)(0x3<<off); }
                        core.sbuf.push_back(e);
                    }
                    in.stage_end=t; core.W=in;
                }
                // X -> S4
                if(core.X && !core.S4 && core.X->stage_end < t){
                    Instr in=*core.X; core.X.reset(); enter_s4(c,in,t); core.S4=in;
                }
                // D -> X
                if(core.D && !core.X && core.D->stage_end < t){
                    Instr &din=*core.D;
                    bool ready=true;
                    if(din.src1>=0){ long long rr=producer_ready(c,din.src1); if(rr>t) ready=false; }
                    if(din.src2>=0){ long long rr=producer_ready(c,din.src2); if(rr>t) ready=false; }
                    long long ordinal = core.retired + (core.W?1:0) + (core.S4?1:0) + 1;
                    if(ordinal > (long long)target_n) ready=false;
                    if(ready){
                        Instr in=din; core.D.reset();
                        if(in.pc >= imem_len[c]){
                            fault=true;
                        }
                        enter_x(c,in,t); core.X=in;
                    }
                }
                // F -> D
                if(core.F && !core.D && core.F->stage_end < t){
                    Instr in=*core.F; core.F.reset(); in.stage_end=t; core.D=in;
                }
                // fetch
                if(!core.F && !core.done) fetch_instr(c,t);
            }
            if(fault){ timeout=true; break; }
            bool alldone=true; for(int c=0;c<3;++c) if(!cores[c].done) alldone=false;
            if(alldone) break;
            // ---- resources (cycle t) ----
            // divider arbitration: grant reserves unit to a DIV in X; service runs in S4.
            // Balances grow while a latched request waits during service; a grant charges its service.
            {
                bool in_service=false;
                if(div_busy && div_owner_core>=0){
                    auto &ocore=cores[div_owner_core];
                    if(ocore.S4 && ocore.S4->seq==div_owner_seq && t>=ocore.S4->s4_cycle && t<ocore.S4->s4_cycle+ocore.S4->div_svc-1) in_service=true;
                }
                if(in_service){
                    for(int c2=0;c2<3;++c2){ auto &core2=cores[c2]; if(core2.X&&core2.X->div_pending&&core2.X->div_eligible<=t){ if(div_balance[c2]<63) div_balance[c2]++; } }
                }
                bool release=false; int released_owner=-1;
                if(div_busy && div_owner_core>=0){
                    auto &ocore=cores[div_owner_core];
                    bool present=(ocore.X&&ocore.X->seq==div_owner_seq)||(ocore.S4&&ocore.S4->seq==div_owner_seq)||(ocore.W&&ocore.W->seq==div_owner_seq);
                    if(!present) release=true;
                    if(ocore.S4 && ocore.S4->seq==div_owner_seq && t>=ocore.S4->s4_cycle+ocore.S4->div_svc-1) release=true;
                    if(ocore.W && ocore.W->seq==div_owner_seq) release=true;
                }
                if(release){ released_owner=div_owner_core; div_busy=false; div_owner_core=-1; div_owner_seq=-1; }
                if(!div_busy){
                    bool other_candidate=false;
                    for(int c2=0;c2<3;++c2){ auto &core2=cores[c2]; if(c2!=released_owner&&core2.X&&core2.X->div_pending&&core2.X->div_eligible<=t) other_candidate=true; }
                    int chosen=-1; long long bestbal=- (1LL<<60);
                    for(int k=0;k<3;++k){ int c2=(div_cursor+k)%3; auto &core2=cores[c2]; if(other_candidate&&c2==released_owner) continue; if(core2.X&&core2.X->div_pending&&core2.X->div_eligible<=t){ if(div_balance[c2]>bestbal){ bestbal=div_balance[c2]; chosen=c2; } } }
                    if(chosen>=0){
                        auto &in=*cores[chosen].X;
                        in.div_pending=false; in.div_granted=true; in.stage_end=t;
                        div_balance[chosen]=std::max(0LL,div_balance[chosen]-(in.div_svc-1));
                        div_busy=true; div_owner_core=chosen; div_owner_seq=in.seq; div_cursor=(chosen+1)%3;
                    }
                }
            }
            start_drains(t);
            // ---- end of cycle ----
            auto it=events.find(t);
            if(it!=events.end()){
                auto evs=it->second; events.erase(it);
                for(auto &e:evs) process_event(e);
            }
            for(int c=0;c<3;++c) reeval_waiting(c,t);
            // control resolution for instrs in X this cycle (x_cycle==t, 1-cycle)
            for(int c=0;c<3;++c){
                auto &core=cores[c];
                if(core.X && core.X->is_control && core.X->x_cycle==t) resolve_control(c,*core.X);
            }
            ++t;
            if(t> (long long)cap+ (long long)1000000) { timeout=true; break; } // safety
        }
        // outputs
        if(!timeout){
            // final drain of store buffers architecturally: apply remaining in global enqueue order
            std::vector<StoreEntry> rest;
            for(int c=0;c<3;++c) for(auto &e:cores[c].sbuf) rest.push_back(e);
            std::sort(rest.begin(),rest.end(),[](const StoreEntry&a,const StoreEntry&b){return a.gseq<b.gseq;});
            for(auto &e:rest) apply_store_bytes(e.addr,e.data,e.mask);
            mem_crc=crc32_bytes(coherent.data(),65536);
        } else {
            mem_crc=crc32_bytes(coherent.data(),65536);
            // keep only records whose core cumulative <= cap (they already are, retire at t<=cap)
            // totals on timeout: set to sums of records
            totals={0,0,0};
            for(auto &r:records_out) totals[r.core]+=r.dt;
        }
        // sort records by core, idx
        std::sort(records_out.begin(),records_out.end(),[](const DeviceVp::Record&a,const DeviceVp::Record&b){ return a.core!=b.core?a.core<b.core:a.idx<b.idx; });
    }
};
} // namespace

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    socket.register_b_transport(this, &DeviceVp::transport);
}

void DeviceVp::run_device(){
    Simulator sim(imem, imem_len, dmem_init, target_n, cap);
    sim.run();
    records=sim.records_out; totals=sim.totals; mem_crc=sim.mem_crc;
    if(sim.timeout) status_word=(2u<<16)|(u32)records.size();
    else status_word=(1u<<16)|(u32)records.size();
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    auto cmd=tx.get_command();
    uint64_t addr=tx.get_address();
    unsigned char* ptr=tx.get_data_ptr();
    if(ptr==nullptr || tx.get_data_length()!=4 || (addr&3u)!=0 || tx.get_streaming_width()!=4){
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE); return;
    }
    u32 value=0; for(int i=0;i<4;++i) value|=(u32)ptr[i]<<(8*i);
    bool is_read=(cmd==tlm::TLM_READ_COMMAND);
    bool is_write=(cmd==tlm::TLM_WRITE_COMMAND);
    if(!is_read&&!is_write){ tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
    auto reply=[&](u32 v){ for(int i=0;i<4;++i) ptr[i]=(unsigned char)(v>>(8*i)); tx.set_response_status(tlm::TLM_OK_RESPONSE); };
    // instruction preload
    if(addr < 0x3000u){
        if(!is_write){ tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE); return; }
        u32 c=(u32)(addr/0x1000u); u32 idx=(u32)((addr%0x1000u)/4u);
        if(c>=3||idx>=1024){ tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE); return; }
        imem[c][idx]=value; if(idx+1>imem_len[c]) imem_len[c]=idx+1;
        reply(value); return;
    }
    if(addr>=0x10000u && addr<0x20000u){
        if(!is_write){ tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE); return; }
        u32 off=(u32)(addr-0x10000u);
        for(int i=0;i<4;++i) dmem_init[off+i]=(uint8_t)(value>>(8*i));
        reply(value); return;
    }
    if(addr==0x20000u){
        if(!is_write){ tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE); return; }
        target_n=value&65535u; reply(value); return;
    }
    if(addr==0x20004u){
        if(!is_write){ tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE); return; }
        if(value&1u){
            run_device();
            u32 elapsed = (status_word>>16)==2u ? cap : std::max({totals[0],totals[1],totals[2]});
            delay += sc_core::sc_time((double)elapsed*10.0, sc_core::SC_NS);
        }
        reply(value); return;
    }
    if(addr==0x20008u){ if(!is_read){tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);return;} reply(status_word); return; }
    if(addr==0x2000Cu){ if(is_write){ cap=value; reply(value);} else reply(cap); return; }
    if(addr>=0x20010u && addr<=0x20018u){
        if(!is_read){tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);return;}
        reply(totals[(addr-0x20010u)/4u]); return;
    }
    if(addr==0x2001Cu){ if(!is_read){tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);return;} reply(mem_crc); return; }
    if(addr>=0x30000u && addr < 0x30000u+16u*96u){
        if(!is_read){tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);return;}
        u32 off=(u32)(addr-0x30000u); u32 idx=off/16u; u32 field=(off%16u)/4u;
        u32 v=0;
        if(idx<records.size()){
            auto &r=records[idx]; v = field==0?r.core:field==1?r.idx:field==2?r.dt:r.digest;
        }
        reply(v); return;
    }
    tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
}
