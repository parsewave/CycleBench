#include "device_vp.h"
#include <algorithm>
#include <cstring>
#include <deque>
#include <optional>
#include <queue>

namespace {
using U = uint32_t;
constexpr U MEMSIZE = 1u<<24;
constexpr U CTRL = 0x10000000u;
U rd32(const unsigned char* p){ return U(p[0]) | (U(p[1])<<8) | (U(p[2])<<16) | (U(p[3])<<24); }
void wr32(unsigned char* p, U v){ p[0]=v; p[1]=v>>8; p[2]=v>>16; p[3]=v>>24; }
int32_t sbyte(uint8_t b){ return b<128 ? int32_t(b) : int32_t(b)-256; }

struct Crc {
    U s=0xffffffffu;
    void byte(uint8_t b){
        s ^= b;
        for(int i=0;i<8;i++) s = (s>>1) ^ ((s&1)?0xedb88320u:0u);
    }
    void word(U v){ for(int i=0;i<4;i++) byte(uint8_t(v>>(8*i))); }
    U report() const { return s ^ 0xffffffffu; }
};

struct TapInfo {
    uint8_t both=0;
    uint32_t act_line=0xffffffffu; // byte addr /32, or none
    uint32_t act_addr=0;
    uint32_t wt_line=0xffffffffu;
    uint32_t idx_line=0xffffffffu;
    uint8_t act_vec_zero=1, wt_vec_zero=1;
};
struct PixelInfo {
    U out_addr=0; U value=0; U crc_after=0; U k=0;
    U desc_idx=0; U pixel_in_desc=0;
    bool direct=false; U post=0; U ostride=0;
    bool any_nz=false;
    std::vector<TapInfo> taps;
    // compressed packet info summary for wt (per tap packet kind) filled later
    std::vector<uint8_t> wt_kind; //0 dense word/other,1 DENSE4,2 ZRUN,3 PAL4,4 SBM4
    std::vector<uint8_t> wt_sbm_pop;
};
struct LineInfo {
    U src=0,dst=0; U crc_after=0; U desc_idx=0; U line_in_desc=0; U row=0; U col=0;
};
struct PacketRec {
    uint8_t kind=0; //1 dense4 2 zrun 3 pal4 4 sbm4 5 reload
    uint64_t start_bit=0,end_bit=0;
    uint8_t pop=0; uint8_t run_len=0; uint8_t base=0;
    std::array<uint8_t,4> pal_idx{};
};
struct DescData {
    DeviceVp::TileDesc d;
    std::vector<PixelInfo> pixels;
    std::vector<PacketRec> packets;
    U epoch_start=0, epoch_after=0;
};

struct CompDec {
    const std::vector<uint8_t>* mem=nullptr;
    U base=0; uint64_t bit=0; // relative bit offset
    std::array<int32_t,16>* pal=nullptr;
    U epoch=0;
    int run_left=0;
    U last_kind=0; U last_pop=0; U packet_line=0; U reloads_before=0;
    std::vector<PacketRec>* packets=nullptr;
    U get(U n){
        U v=0;
        for(U i=0;i<n;i++,bit++){
            uint64_t byteidx = uint64_t(base) + bit/8;
            uint8_t b = byteidx < mem->size() ? (*mem)[size_t(byteidx)] : 0;
            v |= U((b>>(bit%8))&1u)<<i;
        }
        return v;
    }
    // return lanes
    std::array<int32_t,4> next(){
        reloads_before=0;
        if(run_left>0){ run_left--; last_kind=2; last_pop=0; return {0,0,0,0}; }
        while(true){
            packet_line = base/32 + U(bit/256);
            uint64_t sb=bit;
            U tag=get(2);
            if(tag==0){
                std::array<int32_t,4> a{};
                for(int i=0;i<4;i++) a[i]=sbyte(uint8_t(get(8)));
                last_kind=1; last_pop=4;
                if(packets) packets->push_back(PacketRec{1,sb,bit,4,0,0,{}});
                return a;
            } else if(tag==1){
                U cnt=get(4)+1; run_left=int(cnt)-1; last_kind=2; last_pop=0;
                if(packets) packets->push_back(PacketRec{2,sb,bit,0,uint8_t(cnt),0,{}});
                return {0,0,0,0};
            } else if(tag==2){
                U flag=get(1);
                if(flag){
                    U b=get(4);
                    for(int i=0;i<4;i++){ int32_t v=sbyte(uint8_t(get(8))); (*pal)[(b+i)%16]=v; }
                    epoch=(epoch+1)&15; reloads_before++;
                    if(packets) packets->push_back(PacketRec{5,sb,bit,0,0,uint8_t(b),{}});
                    continue;
                } else {
                    std::array<int32_t,4> a{}; std::array<uint8_t,4> pi{};
                    for(int i=0;i<4;i++){ pi[i]=uint8_t(get(4)); a[i]=(*pal)[pi[i]]; }
                    last_kind=3; last_pop=0;
                    if(packets) packets->push_back(PacketRec{3,sb,bit,0,0,0,pi});
                    return a;
                }
            } else {
                U mask=get(4);
                std::array<int32_t,4> a{0,0,0,0};
                U pop=0;
                for(int i=0;i<4;i++) if(mask&(1u<<i)){ a[i]=sbyte(uint8_t(get(8))); pop++; }
                last_kind=4; last_pop=pop;
                if(packets) packets->push_back(PacketRec{4,sb,bit,uint8_t(pop),0,0,{}});
                return a;
            }
        }
    }
};
// ===================== Cycle timing simulator =====================
struct SimOut {
    U total=1; bool done=false;
    std::array<U,3> counts{}; std::array<U,3> crcs{};
    std::vector<DeviceVp::Ckpt> ckpts;
};
// Tunable constants
static constexpr U  K_FIRST_TILE_READY=3;
static constexpr U  K_FIRST_DMA_READY=1;
static constexpr int K_MAC_LAT=2;
static constexpr int K_DIR_LAT_NZ=2;
static constexpr int K_DIR_LAT_Z=2;
static constexpr int K_WAKE_IDLE=14;
static constexpr int K_WAKE_CYCLES=2;
static constexpr int K_CACHE_HIT_LAT=1;
static constexpr int K_BACK_SERVICE_R=6;
static constexpr int K_BACK_PORT_OCC=3;
static constexpr int K_BACK_SERVICE_W=6;
static constexpr int K_EXT_SETUP_HIT=4;
static constexpr int K_EXT_SETUP_EMPTY=4;
static constexpr int K_EXT_SETUP_CONF=6;
static constexpr int K_EXT_TURN=3;
static constexpr int K_EXT_WREC=8;
static constexpr int K_EXT_SPLIT=1;
static constexpr int K_EXT_SLEEP_IDLE=26;
static constexpr int K_EXT_WAKE=11;
static constexpr int K_VEC_LAT_PASS=1;
static constexpr int K_VEC_LAT_RELU=2;
static constexpr int K_VEC_LAT_QUANT=3;
static constexpr int K_CHAIN_AGE=16;
static constexpr int K_CHAIN_URG_FIFO=20;
static constexpr int K_ZERO_FIFO_DELAY=0;
static constexpr int K_PAL_BUSY=0;
static constexpr int K_ACT_COOL=2;
static constexpr int K_ACT_T1=160;
static constexpr int K_ACT_T2=320;
static constexpr int K_ACT_T1_EXIT=128;
static constexpr int K_ACT_T2_EXIT=288;
static constexpr U   K_DMA_DESC_GAP=2;
static constexpr int K_ACC_SERVICE_FIRST=2;
static constexpr int K_ACC_SERVICE_NEXT=2;
static constexpr int K_EXT_MISS_RECYCLE=22;
static constexpr int K_DMA_WR_CHAN=5;

struct Sim {
    using TileDesc = DeviceVp::TileDesc;
    using DmaDesc = DeviceVp::DmaDesc;
    const std::array<std::vector<DescData>,2>& eng_desc;
    const std::vector<DmaDesc>& dmas;
    const std::vector<LineInfo>& dma_lines;
    U limit;
    SimOut out;
    U cycle=0;
    int port_ptr=0;
    int comp_ptr=0;
    U last_busy_cycle=0;
    bool any_busy_ever=false;
    uint64_t progress_ctr=0;
    U last_progress_cycle=0;
    void bump(){ progress_ctr++; last_progress_cycle=cycle; }
    void busy(){ last_busy_cycle=cycle; any_busy_ever=true; }
    // checkpoints raw
    struct CkRaw { U time; int eng; U idx; U crc; uint64_t seq; };
    std::vector<CkRaw> ckraw;
    uint64_t retire_seq=0;
    std::array<U,3> cnt{}; std::array<U,3> crc_rep{};
    void retire(int eng,U add,U crc_after){
        U prev=cnt[eng]; cnt[eng]+=add; crc_rep[eng]=crc_after;
        busy(); bump();
        if(prev/128 < cnt[eng]/128) ckraw.push_back({cycle+1,eng,cnt[eng]/128,crc_after,retire_seq});
        retire_seq++;
    }
    // ---------- generic read request ----------
    enum ReqKind { RK_ROB=0, RK_GATHER=1, RK_DMAREAD=2, RK_MISS=3, RK_SKID=4 };
    enum Chan { CH_ACT=0, CH_WT=1, CH_IDX=2, CH_SEG=3, CH_GATHER=4 };
    struct Req {
        int kind=0; int eng=0; int chan=0; int slot=0; U gen=0;
        U line=0; bool bypass=false; bool gather_origin=false;
        int miss_id=-1; U dma_seq=0; int skid_id=-1;
    };
    struct Completion { U due; Req req; };
    std::vector<Completion> completions;
    void schedule(const Req& r,U delay){ completions.push_back({cycle+delay,r}); }
    // ---------- ROB channel ----------
    struct RobChan {
        int cap=0;
        struct Slot { bool valid=false; U line=0; bool ready=false; bool req_pending=false; size_t last_seen=0; U gen=0; };
        std::vector<Slot> slots;
        struct Item { U line; size_t tap; };
        std::vector<Item> items;
        size_t fetch_idx=0; size_t consume_tap=0; size_t ci=0;
        std::deque<int> pending; U next_gen=1;
        void init(int c, std::vector<Item> it){ cap=c; slots.assign(size_t(c),Slot{}); items=std::move(it); fetch_idx=0; consume_tap=0; ci=0; pending.clear(); }
        int find(U line) const { for(int i=0;i<cap;i++) if(slots[size_t(i)].valid && slots[size_t(i)].line==line) return i; return -1; }
        bool line_ready(U line) const { int i=find(line); return i>=0 && slots[size_t(i)].ready; }
        void advance_ci(){ while(ci<items.size() && items[ci].tap < consume_tap) ci++; }
        int free_slot(){
            advance_ci();
            for(int i=0;i<cap;i++){ Slot& s=slots[size_t(i)];
                if(!s.valid) return i;
                if(s.ready && !s.req_pending && ci > s.last_seen) return i;
            }
            return -1;
        }
        void scan(size_t limit_items=~size_t(0)){
            while(fetch_idx<items.size() && fetch_idx<limit_items){
                U line=items[fetch_idx].line;
                int si=find(line);
                if(si>=0){ if(fetch_idx>slots[size_t(si)].last_seen) slots[size_t(si)].last_seen=fetch_idx; fetch_idx++; continue; }
                int fs=free_slot(); if(fs<0) break;
                Slot ns; ns.valid=true; ns.line=line; ns.ready=false; ns.req_pending=false; ns.last_seen=fetch_idx; ns.gen=next_gen++;
                slots[size_t(fs)]=ns; pending.push_back(fs); fetch_idx++;
            }
        }
        bool all_ready_done() const { return fetch_idx>=items.size() && pending.empty(); }
    };
    // ---------- local banks ----------
    struct LocalJob { int cls=0; int kind=0; Req req; int eng=0; U dma_seq=0; }; // kind0 read 1 direct 2 dma write
    std::array<std::deque<LocalJob>,2> local_q;
    std::array<int,2> local_rr{0,0};
    // ---------- backing ----------
    struct BackJob { int kind=0; Req req; int service=6; }; // kind0 read 1 acc write(skid in req)
    std::deque<BackJob> back_q;
    bool back_busy=false; U back_finish=0; BackJob back_active;
    // ---------- external ----------
    struct ExtLine {
        U line=0; Req req; int bank=0; U page=0;
        int setup_state=0; U setup_ready=0; bool bus_started=false; bool bus_done=false;
    };
    struct ExtTxn {
        bool is_write=false; bool done=false; U admit=0;
        std::vector<ExtLine> lines;
    };
    std::vector<ExtTxn> ext_txns;
    int ext_active=0;
    std::array<int32_t,4> ext_open_page{-1,-1,-1,-1};
    std::array<bool,4> ext_bank_reserved{false,false,false,false};
    std::array<U,4> ext_bank_busy_until{0,0,0,0};
    std::array<U,4> ext_bank_last_end{0,0,0,0};
    std::array<bool,4> ext_bank_seen{false,false,false,false};
    bool bus_active=false; int bus_txn=-1; size_t bus_line=0; U bus_finish=0; int bus_dir=-1; U bus_turn_ready=0;
    bool fabric_read_admit_used=false, fabric_write_admit_used=false;
    bool fabric_can_read() const { return !fabric_read_admit_used && ext_active<8; }
    bool fabric_can_write() const { return !fabric_write_admit_used && ext_active<8; }
    int fabric_rptr=0; int fabric_wptr=0;
    bool dma_wants_read() const {
        if(dma.phase!=1) return false;
        size_t inflight = dma.read_seq>=dma.write_seq? dma.read_seq-dma.write_seq:0;
        return dma.read_seq<dma.desc_end && inflight<8 && dma.stage_next>=dma.read_seq;
    }
    bool dma_wants_write() const {
        if(dma.phase!=1 || dmas.empty()) return false;
        if(dmas[dma.desc_idx].dst<0x2000u) return false;
        return !dma.staging.empty();
    }
    int fabric_admit(bool is_write){
        if(is_write) fabric_write_admit_used=true; else fabric_read_admit_used=true;
        ExtTxn t; t.is_write=is_write; t.admit=cycle;
        ext_txns.push_back(std::move(t)); ext_active++; bump();
        return int(ext_txns.size())-1;
    }
    void fabric_add_line(int tid,U line,const Req& req){
        ExtLine el; el.line=line; el.req=req; el.bank=int(line&3u); el.page=line>>9;
        ext_txns[size_t(tid)].lines.push_back(el);
    }
    // ---------- cache ----------
    struct CacheLine { bool valid=false; U tag=0; uint8_t state=3; int8_t owner=-1; bool shared=false; };
    CacheLine cache[64][4];
    struct Miss {
        U line=0; int bank=0; std::vector<Req> waiters;
        bool submitted=false; bool data_ready=false; bool done=false; bool filled=false; U recycle_until=0;
    };
    std::vector<Miss> misses;
    std::array<std::deque<int>,2> miss_q; // miss ids per bank, front active
    std::array<std::deque<Req>,2> cache_lookup_q;
    std::array<bool,2> cache_lookup_reserved{false,false};
    int cache_find_way(U line) const {
        U set=line&63u; U tag=line>>6;
        for(int w=0;w<4;w++) if(cache[set][w].valid && cache[set][w].tag==tag) return w;
        return -1;
    }
    int cache_miss_for(U line,int bank) const {
        for(int id: miss_q[size_t(bank)]) if(!misses[size_t(id)].done && misses[size_t(id)].line==line) return id;
        return -1;
    }
    bool cache_can_accept(U line){
        int bank=int(line&1u);
        if(cache_lookup_reserved[size_t(bank)]) return false;
        if(int(cache_lookup_q[size_t(bank)].size())>=2) return false;
        if(cache_find_way(line)>=0) return true;
        if(cache_miss_for(line,bank)>=0) return true;
        return int(miss_q[size_t(bank)].size())<3;
    }
    // route classification: 0 local 1 backing 2 external 3 cache
    static int route_of(U line,bool bypass){
        U addr=line*32u;
        if(addr<0x2000u) return 0;
        if(bypass) return addr<0x10000u?1:2;
        return 3;
    }
    // ---------- per-engine ----------
    struct GSlot { bool valid=false; U line=0; bool ready=false; int refs=0; U gen=0; U use=0; U ready_at=0; };
    struct GEntry { bool zero=false; int slot=-1; U gen=0; };
    struct LoopSlot { bool valid=false; U wt=0; U k=0; bool comp=false; U epoch=0; U recency=0; };
    struct Partial { size_t desc_idx=0; size_t pix=0; int slot=0; int bank=0; bool first=false; U ready_cycle=0; };
    struct AccPix { size_t desc_idx=0; size_t pix=0; int total_partials=0; int done_partials=0; bool scanned=false; U scan_cycle=0; };
    struct Engine {
        int id=0;
        int phase=0; //0 wait_ready 1 active 2 wait_drain_direct 3 finished
        U ready_cycle=0;
        size_t desc_idx=0;
        // scanner
        size_t pix=0; size_t tap=0; int lanes_left=0; int beat_both=0;
        bool pixel_active=false; bool pixel_any_beat=false; bool first_nz_pending=true;
        size_t consumed_taps=0; // in desc
        int mac_idle=0; bool mac_asleep=false; int wake_left=0;
        bool beat_this_cycle=false; int lanes_this_cycle=0;
        // direct
        bool direct_pending=false; bool direct_submitted=false; U direct_avail=0; size_t direct_pix=0;
        std::deque<std::pair<size_t,U>> direct_q; bool direct_head_submitted=false;
        // channels
        RobChan act_rob, wt_rob, idx_rob, seg_rob;
        int port_rr=0; U port_busy_until=0;
        // decoder
        size_t pkt_idx=0; size_t pkt_done=0; bool pkt_active=false; int pkt_timer=0; int pkt_emitted=0; int pkt_run_need=0; bool pkt_extra_done=false;
        int dec_q=0; size_t dec_produced=0; size_t dec_total=0;
        std::array<U,16> pal_busy{};
        // gather
        size_t inspect_idx=0;
        std::array<GSlot,4> gslots;
        std::deque<GEntry> assembly;
        std::deque<std::pair<int,U>> gather_pending;
        U gather_gen=1;
        // loop buffer
        std::array<LoopSlot,4> loop_slots; U loop_ctr=0;
        bool loop_hit=false; int loop_slot_idx=-1; bool capturing=false; int captured=0; U loop_ready_cycle=0;
        // acc
        std::deque<Partial> pipe;
        std::deque<Partial> skid;
        std::deque<AccPix> acc_q;
        std::array<int,16> slot_owner; // encoded desc_idx*100000+pix, -1 none
        uint64_t pixels_scanned_total=0, pixels_retired_total=0;
        uint64_t drain_target=0;
        U last_scan_done_cycle=0;
        Engine(){ slot_owner.fill(-1); pal_busy.fill(0); }
    };
    std::array<Engine,2> eng;
    // accumulator banks
    struct AccBank { bool busy=false; U finish=0; Partial cur; int cur_eng=0; };
    std::array<AccBank,4> acc_banks;
    std::array<int,4> acc_bank_rr{0,0,0,0};
    // completion FIFO / chaining / vector / skid out
    struct CompToken { int eng=0; size_t desc_idx=0; size_t pix=0; };
    std::deque<CompToken> comp_fifo;
    struct Chain { std::vector<CompToken> toks; U line=0; U post=0; U age=0; bool has=false; };
    std::array<Chain,2> chain;
    struct VecJob { int eng=0; std::vector<CompToken> toks; U post=0; int timer=0; bool started=false; };
    std::deque<VecJob> vec_q;
    bool vec_busy=false; VecJob vec_active;
    struct SkidOut { int id=0; int eng=0; U out_line=0; bool submitted=false; bool done=false; };
    std::deque<SkidOut> skid_out;
    int next_skid_id=1;
    int vec_lanes_this_cycle=0;
    // activity throttle
    int activity=0; int throttle_tier=0; U throttle_phase=0;
    bool throttle_allow() const {
        if(throttle_tier==0) return true;
        if(throttle_tier==1) return (throttle_phase%4u)!=3u;
        return (throttle_phase%2u)==0u;
    }
    // ---------- DMA ----------
    struct DmaState {
        int phase=0; U ready_cycle=0; size_t desc_idx=0;
        size_t desc_base=0, desc_end=0;
        size_t read_seq=0, write_seq=0, stage_next=0;
        std::deque<U> staging;
        std::vector<char> arrived;
        bool local_wr_pending=false; U wr_busy_until=0; int wr_txn=-1;
    } dma;
    std::vector<size_t> dma_desc_base; // per desc start seq
    // helpers
    const DescData& cdesc(const Engine& e) const { return eng_desc[size_t(e.id)][e.desc_idx]; }
    const PixelInfo& pix_at(int e,size_t di,size_t p) const { return eng_desc[size_t(e)][di].pixels[p]; }
    const TapInfo& tap_at(const DescData& dd,size_t tg) const {
        size_t k=dd.d.k; return dd.pixels[tg/k].taps[tg%k];
    }
    Sim(const std::array<std::vector<DescData>,2>& ed,const std::vector<DmaDesc>& dm,const std::vector<LineInfo>& dl,U lim)
        : eng_desc(ed), dmas(dm), dma_lines(dl), limit(lim?lim:2000000u) {
        ext_txns.reserve(65536);
        for(int i=0;i<2;i++){ eng[size_t(i)].id=i; eng[size_t(i)].phase = eng_desc[size_t(i)].empty()?3:0; eng[size_t(i)].ready_cycle=K_FIRST_TILE_READY; }
        dma.arrived.assign(dma_lines.size(),0);
        dma_desc_base.assign(dmas.size(),0);
        for(size_t i=0;i<dma_lines.size();i++){ if(i==0 || dma_lines[i].desc_idx!=dma_lines[i-1].desc_idx){ if(dma_lines[i].desc_idx<dma_desc_base.size()) dma_desc_base[dma_lines[i].desc_idx]=i; } }
        if(dmas.empty()){ dma.phase=3; }
        else { dma.phase=0; dma.ready_cycle=K_FIRST_DMA_READY; dma.desc_base=0; dma.desc_end=0; for(auto&li:dma_lines) if(li.desc_idx==0) dma.desc_end++; dma.read_seq=0; dma.write_seq=0; dma.stage_next=0; }
    }
    // methods (defined below in class body via inline after full decl not possible; implemented as member functions following)
    void start_descriptor(Engine& e);
    void finish_scanner_descriptor(Engine& e);
    SimOut run();
    void apply_completions();
    void complete_req(const Req& r);
    void submit_read(const Req& r);
    bool read_feasible(const Req& r);
    void step_fetchers(Engine& e);
    void step_read_ports();
    void step_decoder(Engine& e);
    void step_inspection(Engine& e);
    bool act_ready(Engine& e,const TapInfo& ti,int ahead);
    bool wt_ready(Engine& e,const PixelInfo& pi,size_t t,int ahead);
    bool tap_ready(Engine& e,size_t pix,size_t t,int ahead);
    void consume_tap(Engine& e,size_t pix,size_t t);
    void step_scanner(Engine& e);
    void pixel_scan_done(Engine& e);
    void step_acc_banks();
    void step_completion();
    void step_chain_vec();
    void step_skid_out();
    void step_dma();
    void step_local_banks();
    void step_cache();
    void step_backing();
    void step_external();
    void start_ext_setups();
    void step_activity();
    bool all_done();
    bool eng_scanning_done(const Engine& e) const {
        return e.phase==3 || (e.phase!=1 && e.desc_idx>=eng_desc[size_t(e.id)].size());
    }
};
// ===================== Sim method implementations =====================
inline void Sim::complete_req(const Req& r){
    bump();
    if(r.kind==RK_ROB){
        Engine& e=eng[size_t(r.eng)];
        RobChan* rc = r.chan==CH_ACT?&e.act_rob : r.chan==CH_WT?&e.wt_rob : r.chan==CH_IDX?&e.idx_rob : &e.seg_rob;
        if(r.slot>=0 && r.slot<int(rc->slots.size())){
            auto& s=rc->slots[size_t(r.slot)];
            if(s.valid && s.gen==r.gen && s.line==r.line){ s.ready=true; s.req_pending=false; }
        }
    } else if(r.kind==RK_GATHER){
        Engine& e=eng[size_t(r.eng)];
        if(r.slot>=0 && r.slot<4){ auto& s=e.gslots[size_t(r.slot)]; if(s.valid && s.gen==r.gen && s.line==r.line){ s.ready=true; s.ready_at=cycle+2; } }
    } else if(r.kind==RK_DMAREAD){
        if(r.dma_seq<dma.arrived.size()) dma.arrived[r.dma_seq]=1;
    } else if(r.kind==RK_MISS){
        if(r.miss_id>=0 && r.miss_id<int(misses.size())) misses[size_t(r.miss_id)].data_ready=true;
    } else if(r.kind==RK_SKID){
        for(auto& so: skid_out) if(so.id==r.skid_id) so.done=true;
    }
}
inline void Sim::apply_completions(){
    for(size_t i=0;i<completions.size();){
        if(completions[i].due<=cycle){ Req r=completions[i].req; completions[i]=completions.back(); completions.pop_back(); complete_req(r); }
        else i++;
    }
}
inline bool Sim::read_feasible(const Req& r){
    int rt=route_of(r.line,r.bypass);
    if(rt==2) return fabric_can_read();
    if(rt==3) return cache_can_accept(r.line);
    return true;
}
inline void Sim::submit_read(const Req& r){
    bump();
    int rt=route_of(r.line,r.bypass);
    if(rt==0){
        LocalJob j; j.cls=r.eng; j.kind=0; j.req=r; j.eng=r.eng;
        local_q[r.line&1u].push_back(j);
    } else if(rt==1){
        BackJob j; j.kind=0; j.req=r; j.service=K_BACK_SERVICE_R; back_q.push_back(j);
    } else if(rt==2){
        int tid=fabric_admit(false); fabric_add_line(tid,r.line,r);
    } else {
        size_t bank=r.line&1u; cache_lookup_reserved[bank]=true; cache_lookup_q[bank].push_back(r);
    }
}
inline void Sim::start_descriptor(Engine& e){
    const DescData& dd=cdesc(e);
    const TileDesc& d=dd.d;
    e.phase=1; e.pix=0; e.tap=0; e.lanes_left=0; e.pixel_active=false;
    e.consumed_taps=0; e.direct_pending=false; e.direct_submitted=false; e.direct_q.clear(); e.direct_head_submitted=false;
    size_t taps_total=size_t(d.h)*d.w*d.k;
    size_t npix=size_t(d.h)*d.w;
    // loop lookup
    e.loop_hit=false; e.loop_slot_idx=-1; e.capturing=false; e.captured=0;
    if(d.reuse){
        for(int i=0;i<4;i++){ LoopSlot& s=e.loop_slots[size_t(i)];
            if(s.valid && s.wt==d.wt && s.k==d.k && s.comp==d.comp && (!d.comp || s.epoch==dd.epoch_start)){
                e.loop_hit=true; e.loop_slot_idx=i; s.recency=++e.loop_ctr; break;
            }
        }
        e.capturing=!e.loop_hit;
    }
    // act / idx items
    if(!d.gather){
        std::vector<RobChan::Item> items; items.reserve(taps_total);
        for(size_t tg=0;tg<taps_total;tg++) items.push_back({tap_at(dd,tg).act_line,tg});
        e.act_rob.init(4,std::move(items));
    } else {
        std::vector<RobChan::Item> items; items.reserve(taps_total);
        for(size_t tg=0;tg<taps_total;tg++) items.push_back({tap_at(dd,tg).idx_line,tg});
        e.idx_rob.init(2,std::move(items));
        for(auto& s:e.gslots) s=GSlot{};
        e.assembly.clear(); e.gather_pending.clear(); e.inspect_idx=0;
    }
    // wt
    if(d.comp){
        size_t nseg=0;
        for(auto& p: dd.packets){ size_t s1=p.end_bit? size_t((p.end_bit-1)/256):0; if(s1+1>nseg) nseg=s1+1; }
        std::vector<RobChan::Item> items;
        for(size_t s=0;s<nseg;s++){
            size_t last=0; for(size_t pi=0;pi<dd.packets.size();pi++){ auto& p=dd.packets[pi]; size_t s0=size_t(p.start_bit/256); size_t s1=p.end_bit?size_t((p.end_bit-1)/256):s0; if(s>=s0 && s<=s1) last=pi; }
            items.push_back({d.wt/32+U(s), last+1});
        }
        e.seg_rob.init(3,std::move(items));
        e.pkt_idx=0; e.pkt_done=0; e.pkt_active=false; e.pkt_timer=0; e.dec_q=0; e.dec_produced=0;
        e.dec_total = d.reuse? d.k : npix*d.k;
    } else {
        std::vector<RobChan::Item> items; items.reserve(taps_total);
        for(size_t tg=0;tg<taps_total;tg++){
            size_t p=tg/d.k, t=tg%d.k;
            if(d.reuse){
                if(e.loop_hit){ if(t<8) continue; }
                else { if(!(p==0 || t>=8)) continue; }
            }
            items.push_back({tap_at(dd,tg).wt_line,tg});
        }
        e.wt_rob.init(2,std::move(items));
    }
    bump();
}
inline void Sim::finish_scanner_descriptor(Engine& e){
    bump();
    bool was_direct=cdesc(e).d.direct;
    if(e.desc_idx+1>=eng_desc[size_t(e.id)].size()){ e.desc_idx++; e.phase=3; return; }
    bool next_direct=eng_desc[size_t(e.id)][e.desc_idx+1].d.direct;
    e.desc_idx++;
    if(!was_direct && next_direct){ e.phase=2; e.drain_target=e.pixels_scanned_total; }
    else { e.phase=0; e.ready_cycle=cycle+(was_direct?5u:1u); }
}
inline void Sim::pixel_scan_done(Engine& e){
    const DescData& dd=cdesc(e);
    const TileDesc& d=dd.d;
    e.pixels_scanned_total++;
    e.last_scan_done_cycle=cycle;
    if(e.capturing && e.pix==0){
        // allocate loop slot (LRU)
        int slot=-1; U best=0xffffffffu;
        for(int i=0;i<4;i++){ LoopSlot& s=e.loop_slots[size_t(i)]; if(!s.valid){ slot=i; break; } if(s.recency<best){ best=s.recency; slot=i; } }
        LoopSlot ns; ns.valid=true; ns.wt=d.wt; ns.k=d.k; ns.comp=d.comp; ns.epoch=dd.epoch_after; ns.recency=++e.loop_ctr;
        e.loop_slots[size_t(slot)]=ns; e.loop_slot_idx=slot; e.capturing=false; e.loop_ready_cycle=cycle+2;
    }
    if(d.direct){
        e.direct_q.push_back({e.pix, cycle+U(e.pixel_any_beat?K_DIR_LAT_NZ:K_DIR_LAT_Z)});
        e.pix++; e.tap=0; e.pixel_active=false;
        return;
    }
    // ACC: mark AccPix scanned
    for(auto& ap: e.acc_q){ if(ap.desc_idx==e.desc_idx && ap.pix==e.pix){ ap.scanned=true; ap.scan_cycle=cycle; break; } }
    e.pix++; e.tap=0; e.pixel_active=false;
    if(e.pix>=dd.pixels.size()) finish_scanner_descriptor(e);
}
inline bool Sim::act_ready(Engine& e,const TapInfo& ti,int ahead){
    const DescData& dd=cdesc(e);
    if(dd.d.gather){
        if(int(e.assembly.size())<=ahead) return false;
        const GEntry& ge=e.assembly[size_t(ahead)];
        if(ge.zero) return true;
        const GSlot& s=e.gslots[size_t(ge.slot)];
        (void)ti;
        return s.valid && s.gen==ge.gen && s.ready && cycle>=s.ready_at;
    }
    return e.act_rob.line_ready(ti.act_line);
}
inline bool Sim::wt_ready(Engine& e,const PixelInfo& pi,size_t t,int ahead){
    const DescData& dd=cdesc(e);
    const TileDesc& d=dd.d;
    const TapInfo& ti=pi.taps[t];
    if(d.comp){
        if(d.reuse){
            if(e.loop_hit) return true;
            if(e.pix==0) return e.dec_q>ahead;
            return cycle>=e.loop_ready_cycle;
        }
        return e.dec_q>ahead;
    }
    if(d.reuse){
        if(t<8){
            if(e.loop_hit) return true;
            if(e.pix==0) return e.wt_rob.line_ready(ti.wt_line);
            return cycle>=e.loop_ready_cycle;
        }
        return e.wt_rob.line_ready(ti.wt_line);
    }
    return e.wt_rob.line_ready(ti.wt_line);
}
inline bool Sim::tap_ready(Engine& e,size_t pix,size_t t,int ahead){
    const DescData& dd=cdesc(e);
    const PixelInfo& pi=dd.pixels[pix];
    return act_ready(e,pi.taps[t],ahead) && wt_ready(e,pi,t,ahead);
}
inline void Sim::consume_tap(Engine& e,size_t pix,size_t t){
    const DescData& dd=cdesc(e);
    const TileDesc& d=dd.d;
    e.consumed_taps++;
    if(d.gather){
        if(!e.assembly.empty()){
            GEntry ge=e.assembly.front(); e.assembly.pop_front();
            if(!ge.zero && ge.slot>=0){ GSlot& s=e.gslots[size_t(ge.slot)]; if(s.valid && s.gen==ge.gen){ s.refs--; if(s.refs<=0) s.valid=false; } }
        }
    }
    if(d.comp){
        if(d.reuse){ if(pix==0 && !e.loop_hit){ if(e.dec_q>0) e.dec_q--; e.captured++; } }
        else if(e.dec_q>0) e.dec_q--;
    } else if(d.reuse && pix==0 && e.capturing){ e.captured++; }
    (void)t;
}
inline void Sim::step_scanner(Engine& e){
    e.beat_this_cycle=false; e.lanes_this_cycle=0;
    // move due partials pipe -> skid (also after scanner finished the descriptor)
    while(!e.pipe.empty() && e.pipe.front().ready_cycle<=cycle && e.skid.size()<2){
        e.skid.push_back(e.pipe.front()); e.pipe.pop_front(); bump();
    }
    if(e.phase!=1) return;
    const DescData& dd=cdesc(e);
    const TileDesc& d=dd.d;
    if(e.direct_q.size()>=4) return;
    if(e.wake_left>0){ e.wake_left--; if(e.wake_left==0){ e.mac_asleep=false; e.mac_idle=0; } return; }
    if(e.pix>=dd.pixels.size()) return;
    if(!e.pixel_active){
        e.pixel_active=true; e.pixel_any_beat=false; e.first_nz_pending=true;
        if(!d.direct){
            AccPix ap; ap.desc_idx=e.desc_idx; ap.pix=e.pix;
            int tot=0; for(auto& ti: dd.pixels[e.pix].taps) if(ti.both>0) tot++;
            ap.total_partials=tot; e.acc_q.push_back(ap);
        }
    }
    if(e.pipe.size()+e.skid.size()>=4) return;
    const PixelInfo& pi=dd.pixels[e.pix];
    auto finish_tap_beat=[&](){
        consume_tap(e,e.pix,e.tap);
        if(!d.direct){
            Partial pt; pt.desc_idx=e.desc_idx; pt.pix=e.pix; pt.slot=int(e.pix&15u); pt.bank=int(e.pix&3u);
            pt.first=e.first_nz_pending; pt.ready_cycle=cycle+U(K_MAC_LAT);
            e.first_nz_pending=false; e.pipe.push_back(pt);
        }
        e.tap++;
        if(e.tap>=d.k) pixel_scan_done(e);
    };
    if(e.lanes_left>0){
        if(!throttle_allow()) return;
        int lanes=std::min(2,e.lanes_left); e.lanes_left-=lanes;
        e.lanes_this_cycle=lanes; e.beat_this_cycle=true; e.mac_idle=0; e.pixel_any_beat=true;
        if(e.lanes_left==0) finish_tap_beat();
        return;
    }
    if(e.tap>=d.k){ pixel_scan_done(e); return; }
    const TapInfo& ti=pi.taps[e.tap];
    if(ti.both==0){
        if(!tap_ready(e,e.pix,e.tap,0)) return;
        bool pair=false;
        if(e.tap+1<d.k && pi.taps[e.tap+1].both==0 && tap_ready(e,e.pix,e.tap+1,1)){
            pair=true;
        }
        consume_tap(e,e.pix,e.tap); e.tap++;
        if(pair){ consume_tap(e,e.pix,e.tap); e.tap++; }
        if(e.tap>=d.k) pixel_scan_done(e);
        return;
    }
    // nonzero tap start
    if(!tap_ready(e,e.pix,e.tap,0)) return;
    if(!d.direct && e.first_nz_pending){
        int slot=int(e.pix&15u); int code=int(e.desc_idx*100000+e.pix);
        if(e.slot_owner[size_t(slot)]!=-1 && e.slot_owner[size_t(slot)]!=code) return;
        e.slot_owner[size_t(slot)]=code;
    }
    if(e.mac_asleep){ e.wake_left=K_WAKE_CYCLES; return; }
    if(!throttle_allow()) return;
    e.lanes_left=int(ti.both);
    int lanes=std::min(2,e.lanes_left); e.lanes_left-=lanes;
    e.lanes_this_cycle=lanes; e.beat_this_cycle=true; e.mac_idle=0; e.pixel_any_beat=true;
    if(e.lanes_left==0) finish_tap_beat();
}
inline void Sim::step_acc_banks(){
    for(int b=0;b<4;b++){
        AccBank& bk=acc_banks[size_t(b)];
        if(bk.busy && cycle>=bk.finish){
            bk.busy=false; busy(); bump();
            Engine& e=eng[size_t(bk.cur_eng)];
            for(auto& ap: e.acc_q){ if(ap.desc_idx==bk.cur.desc_idx && ap.pix==bk.cur.pix){ ap.done_partials++; break; } }
        }
    }
    bool eng_xfer_used[2]={false,false};
    for(int b=0;b<4;b++){
        AccBank& bk=acc_banks[size_t(b)];
        if(bk.busy) continue;
        for(int att=0;att<2;att++){
            int ei=(acc_bank_rr[size_t(b)]+att)&1;
            Engine& e=eng[size_t(ei)];
            if(eng_xfer_used[ei]) continue;
            if(!e.skid.empty() && e.skid.front().bank==b){
                eng_xfer_used[ei]=true;
                Partial cp=e.skid.front(); e.skid.pop_front();
                bk.cur=cp; bk.cur_eng=ei; bk.busy=true;
                bk.finish=cycle+U(cp.first?K_ACC_SERVICE_FIRST:K_ACC_SERVICE_NEXT);
                acc_bank_rr[size_t(b)]=ei^1; bump();
                break;
            }
        }
    }
}
inline void Sim::step_completion(){
    int order[2]={comp_ptr, comp_ptr^1};
    int moved=0;
    for(int oi=0;oi<2;oi++){
        Engine& e=eng[size_t(order[oi])];
        while(!e.acc_q.empty()){
            AccPix& ap=e.acc_q.front();
            if(!ap.scanned || ap.done_partials<ap.total_partials) break;
            if(ap.total_partials==0 && cycle<ap.scan_cycle+U(K_ZERO_FIFO_DELAY)) break;
            if(comp_fifo.size()>=24) break;
            CompToken tok; tok.eng=e.id; tok.desc_idx=ap.desc_idx; tok.pix=ap.pix;
            comp_fifo.push_back(tok); moved|=1<<order[oi];
            int slot=int(ap.pix&15u); int code=int(ap.desc_idx*100000+ap.pix);
            if(e.slot_owner[size_t(slot)]==code) e.slot_owner[size_t(slot)]=-1;
            e.acc_q.pop_front(); bump();
        }
    }
    if(moved==3) comp_ptr^=1;
}
inline void Sim::step_chain_vec(){
    vec_lanes_this_cycle=0;
    auto try_flush=[&](int ei)->bool{
        Chain& ch=chain[size_t(ei)];
        if(!ch.has || ch.toks.empty()) return false;
        if(vec_q.size()>=2) return false;
        VecJob vj; vj.eng=ei; vj.toks=ch.toks; vj.post=ch.post;
        vec_q.push_back(std::move(vj));
        ch.toks.clear(); ch.has=false; ch.age=0; bump();
        return true;
    };
    for(int ei=0;ei<2;ei++){ Chain& ch=chain[size_t(ei)]; if(ch.has) ch.age++; }
    // forced flushes
    for(int ei=0;ei<2;ei++){
        Chain& ch=chain[size_t(ei)];
        if(!ch.has) continue;
        bool drain=false;
        Engine& e=eng[size_t(ei)];
        bool fifo_has=false; for(auto& t:comp_fifo) if(t.eng==ei) fifo_has=true;
        if(e.acc_q.empty() && !fifo_has && (e.phase==3 || e.phase==2)) drain=true;
        if(e.acc_q.empty() && !fifo_has && e.phase==0){
            if(e.desc_idx>=eng_desc[size_t(ei)].size()) drain=true;
            else if(eng_desc[size_t(ei)][e.desc_idx].d.direct) drain=true;
        }
        bool allz=true; for(auto& tk:ch.toks) if(pix_at(tk.eng,tk.desc_idx,tk.pix).any_nz) allz=false;
        bool urg2 = allz && int(comp_fifo.size())>=K_CHAIN_URG_FIFO && ch.toks.size()>=2;
        if(ch.toks.size()>=4 || urg2 || ch.age>=U(K_CHAIN_AGE) || drain) try_flush(ei);
    }
    // move FIFO tokens into chains
    while(!comp_fifo.empty()){
        CompToken tok=comp_fifo.front();
        Chain& ch=chain[size_t(tok.eng)];
        const PixelInfo& pi=pix_at(tok.eng,tok.desc_idx,tok.pix);
        U line=pi.out_addr/32u;
        if(!ch.has){
            ch.has=true; ch.toks.clear(); ch.toks.push_back(tok); ch.line=line; ch.post=pi.post; ch.age=0;
            comp_fifo.pop_front(); bump(); continue;
        }
        size_t cap=4;
        if(int(comp_fifo.size())>=K_CHAIN_URG_FIFO && !pi.any_nz){
            bool allz=true; for(auto& tk:ch.toks) if(pix_at(tk.eng,tk.desc_idx,tk.pix).any_nz) allz=false;
            if(allz) cap=2;
        }
        if(ch.line==line && ch.post==pi.post && ch.toks.size()<cap){
            ch.toks.push_back(tok); comp_fifo.pop_front(); bump(); continue;
        }
        if(!try_flush(tok.eng)) break;
    }
    for(int ei=0;ei<2;ei++){ Chain& ch=chain[size_t(ei)]; if(ch.has && ch.toks.size()>=4) try_flush(ei); }
    // vector server
    if(vec_busy){
        if(throttle_allow()){
            vec_active.timer--;
        }
        if(vec_active.timer<=0){
            // count non-done skid entries
            size_t active_skid=0; for(auto& so:skid_out) if(!so.done) active_skid++;
            if(active_skid<2){
                SkidOut so; so.id=next_skid_id++; so.eng=vec_active.eng;
                const PixelInfo& pi0=pix_at(vec_active.toks[0].eng,vec_active.toks[0].desc_idx,vec_active.toks[0].pix);
                so.out_line=pi0.out_addr/32u;
                for(auto& tok: vec_active.toks){
                    const PixelInfo& pi=pix_at(tok.eng,tok.desc_idx,tok.pix);
                    retire(tok.eng,pi.k,pi.crc_after);
                    eng[size_t(tok.eng)].pixels_retired_total++;
                }
                skid_out.push_back(so);
                vec_busy=false; bump();
            }
        }
    }
    if(!vec_busy && !vec_q.empty()){
        vec_active=vec_q.front(); vec_q.pop_front();
        vec_busy=true;
        if(vec_active.post!=0) vec_lanes_this_cycle=std::min(4,int(vec_active.toks.size()));
        vec_active.timer = vec_active.post==0?K_VEC_LAT_PASS : vec_active.post==1?K_VEC_LAT_RELU : K_VEC_LAT_QUANT;
        bump();
    }
}
inline void Sim::step_skid_out(){
    for(size_t i=0;i<skid_out.size();){
        if(skid_out[i].done){ skid_out.erase(skid_out.begin()+int(i)); busy(); }
        else i++;
    }
    for(auto& so: skid_out){
        if(so.submitted || so.done) continue;
        U addr=so.out_line*32u;
        if(addr<0x10000u){
            BackJob j; j.kind=1; j.service=K_BACK_SERVICE_W;
            j.req.kind=RK_SKID; j.req.skid_id=so.id; j.req.line=so.out_line;
            back_q.push_back(j); so.submitted=true; bump();
        } else {
            if(!fabric_can_write()) break;
            if(fabric_wptr==1 && dma_wants_write()) break;
            int tid=fabric_admit(true);
            if(dma_wants_write()) fabric_wptr=1;
            Req r; r.kind=RK_SKID; r.skid_id=so.id; r.line=so.out_line;
            fabric_add_line(tid,so.out_line,r);
            so.submitted=true; bump();
            break;
        }
    }
}
inline void Sim::step_inspection(Engine& e){
    if(e.phase!=1) return;
    const DescData& dd=cdesc(e);
    if(!dd.d.gather) return;
    size_t taps_total=size_t(dd.d.h)*dd.d.w*dd.d.k;
    int n=0;
    while(n<2 && e.inspect_idx<taps_total){
        if(e.assembly.size()>=16) break;
        const TapInfo& ti=tap_at(dd,e.inspect_idx);
        if(!e.idx_rob.line_ready(ti.idx_line)) break;
        if(ti.act_line==0xffffffffu){
            GEntry ge; ge.zero=true; e.assembly.push_back(ge);
            e.inspect_idx++; n++; continue;
        }
        int found=-1;
        for(int s=0;s<4;s++) if(e.gslots[size_t(s)].valid && e.gslots[size_t(s)].line==ti.act_line) found=s;
        if(found>=0){
            if(e.gslots[size_t(found)].refs>=8) break;
            e.gslots[size_t(found)].refs++;
            GEntry ge; ge.zero=false; ge.slot=found; ge.gen=e.gslots[size_t(found)].gen;
            e.assembly.push_back(ge); e.inspect_idx++; n++; continue;
        }
        int fr=-1;
        for(int s=0;s<4;s++) if(!e.gslots[size_t(s)].valid) fr=s;
        if(fr<0) break;
        GSlot ns; ns.valid=true; ns.line=ti.act_line; ns.ready=false; ns.refs=1; ns.gen=e.gather_gen++;
        e.gslots[size_t(fr)]=ns; e.gather_pending.push_back({fr,cycle+1});
        GEntry ge; ge.zero=false; ge.slot=fr; ge.gen=ns.gen;
        e.assembly.push_back(ge); e.inspect_idx++; n++;
        bump();
    }
}
inline void Sim::step_decoder(Engine& e){
    if(e.phase!=1) return;
    const DescData& dd=cdesc(e);
    const TileDesc& d=dd.d;
    if(!d.comp) return;
    if(d.reuse && e.loop_hit) return;
    if(!e.pkt_active){
        if(e.pkt_idx>=dd.packets.size()) return;
        if(e.dec_produced>=e.dec_total) return;
        const PacketRec& p=dd.packets[e.pkt_idx];
        U s0=U(p.start_bit/256); U s1=p.end_bit?U((p.end_bit-1)/256):s0;
        for(U s=s0;s<=s1;s++) if(!e.seg_rob.line_ready(d.wt/32+s)) return;
        if(p.kind==3){ for(int i=0;i<4;i++) if(e.pal_busy[p.pal_idx[size_t(i)]]>cycle) return; }
        e.pkt_active=true; e.pkt_emitted=0; e.pkt_extra_done=(s0==s1);
        if(p.kind==1) e.pkt_timer=1;
        else if(p.kind==3) e.pkt_timer=1;
        else if(p.kind==4) e.pkt_timer = p.pop==0?1:1+(int(p.pop)+1)/2;
        else if(p.kind==5) e.pkt_timer=2;
        else if(p.kind==2){ size_t rem=e.dec_total-e.dec_produced; e.pkt_run_need=int(std::min<size_t>(p.run_len,rem)); e.pkt_timer=0; }
        else e.pkt_timer=1;
        if(s0!=s1 && p.kind!=2) e.pkt_timer+=1;
        if(e.pkt_idx==0 && e.dec_produced==0){ if(p.kind==2) e.pkt_extra_done=false; else e.pkt_timer+=1; }
        bump();
    }
    const PacketRec& p=dd.packets[e.pkt_idx];
    if(p.kind==2){
        if(!e.pkt_extra_done){ e.pkt_extra_done=true; return; }
        int can=std::min(2, std::min(e.pkt_run_need-e.pkt_emitted, 4-e.dec_q));
        if(can<=0) return;
        e.pkt_emitted+=can; e.dec_q+=can; e.dec_produced+=size_t(can);
        if(e.pkt_emitted>=e.pkt_run_need){ e.pkt_active=false; e.pkt_idx++; e.pkt_done++; bump(); }
    } else {
        e.pkt_timer--;
        if(e.pkt_timer>0) return;
        if(p.kind==5){
            for(int i=0;i<4;i++) e.pal_busy[size_t((p.base+i)%16)]=cycle+U(K_PAL_BUSY+i);
            e.pkt_active=false; e.pkt_idx++; e.pkt_done++; bump();
        } else {
            if(e.dec_q>=4){ e.pkt_timer=0; return; }
            e.dec_q++; e.dec_produced++;
            e.pkt_active=false; e.pkt_idx++; e.pkt_done++; bump();
        }
    }
}
inline void Sim::step_fetchers(Engine& e){
    if(e.phase!=1) return;
    const DescData& dd=cdesc(e);
    const TileDesc& d=dd.d;
    if(!d.gather){ e.act_rob.consume_tap=e.consumed_taps; e.act_rob.scan(); }
    else { e.idx_rob.consume_tap=e.inspect_idx; e.idx_rob.scan(); }
    if(d.comp){ if(!(d.reuse && e.loop_hit)){ e.seg_rob.consume_tap=e.pkt_done; e.seg_rob.scan(); } }
    else { e.wt_rob.consume_tap=e.consumed_taps; e.wt_rob.scan(); }
}
inline void Sim::step_read_ports(){
    int order[2]={port_ptr, port_ptr^1};
    int submitted=0;
    for(int oi=0;oi<2;oi++){
        Engine& e=eng[size_t(order[oi])];
        if(e.phase!=1) continue;
        if(cycle<e.port_busy_until) continue;
        const DescData& dd=cdesc(e);
        const TileDesc& d=dd.d;
        for(int iter=0;iter<5;iter++){
            int ch=(e.port_rr+iter)%5;
            bool has=false; Req r; r.eng=e.id; r.chan=ch; r.bypass=d.bypass;
            RobChan* rc=nullptr;
            if(ch==CH_ACT && !d.gather) rc=&e.act_rob;
            else if(ch==CH_WT && !d.comp) rc=&e.wt_rob;
            else if(ch==CH_IDX && d.gather) rc=&e.idx_rob;
            else if(ch==CH_SEG && d.comp && !(d.reuse && e.loop_hit)) rc=&e.seg_rob;
            if(rc){
                if(rc->pending.empty()) continue;
                int si=rc->pending.front();
                r.kind=RK_ROB; r.slot=si; r.gen=rc->slots[size_t(si)].gen; r.line=rc->slots[size_t(si)].line; has=true;
                if(!read_feasible(r)) continue;
                rc->slots[size_t(si)].req_pending=true; rc->pending.pop_front();
                if(route_of(r.line,r.bypass)==1){ U est=back_busy?back_finish:cycle; for(auto& bj:back_q) est+=U(bj.service); if(est>e.port_busy_until) e.port_busy_until=est; }
                submit_read(r); submitted++; e.port_rr=ch+1; break;
            }
            if(ch==CH_GATHER && d.gather){
                if(e.gather_pending.empty()) continue;
                if(e.gather_pending.front().second>cycle) continue;
                int si=e.gather_pending.front().first;
                r.kind=RK_GATHER; r.slot=si; r.gen=e.gslots[size_t(si)].gen; r.line=e.gslots[size_t(si)].line; r.gather_origin=true; has=true;
                if(!read_feasible(r)) continue;
                e.gather_pending.pop_front();
                if(route_of(r.line,r.bypass)==1){ U est=back_busy?back_finish:cycle; for(auto& bj:back_q) est+=U(bj.service); if(est>e.port_busy_until) e.port_busy_until=est; }
                submit_read(r); submitted++; e.port_rr=ch+1; break;
            }
            (void)has;
        }
    }
    if(submitted>=2) port_ptr^=1;
}
inline void Sim::step_dma(){
    if(dma.phase==3 || dmas.empty()) return;
    if(dma.phase==0 && cycle<dma.ready_cycle) return;
    dma.phase=1;
    const DmaDesc& d=dmas[dma.desc_idx];
    while(dma.stage_next<dma.desc_end && dma.arrived[dma.stage_next]){
        dma.staging.push_back(U(dma.stage_next)); dma.stage_next++;
    }
    // read issue
    size_t inflight = dma.read_seq>=dma.write_seq? dma.read_seq-dma.write_seq:0;
    if(dma.read_seq<dma.desc_end && inflight<8 && dma.stage_next>=dma.read_seq && fabric_can_read()){
        const LineInfo& li=dma_lines[dma.read_seq];
        size_t row_remain = d.lines - li.col;
        size_t burst=std::min<size_t>(4,row_remain);
        burst=std::min(burst, dma.desc_end-dma.read_seq);
        burst=std::min(burst, 8-inflight);
        if(burst>0){
            int tid=fabric_admit(false); fabric_rptr=0;
            for(size_t i=0;i<burst;i++){
                size_t seq=dma.read_seq+i;
                Req r; r.kind=RK_DMAREAD; r.dma_seq=U(seq); r.line=dma_lines[seq].src/32u;
                fabric_add_line(tid,r.line,r);
            }
            dma.read_seq+=burst; bump();
        }
    }
    // write issue
    bool local_dst = d.dst<0x2000u;
    if(local_dst){
        if(!dma.staging.empty() && !dma.local_wr_pending && cycle>=dma.wr_busy_until){
            U seq=dma.staging.front();
            LocalJob j; j.cls=4; j.kind=2; j.dma_seq=seq;
            U dstline=dma_lines[seq].dst/32u;
            local_q[dstline&1u].push_back(j);
            dma.local_wr_pending=true; bump();
        }
    } else {
        if(!dma.staging.empty()){
            const LineInfo& li=dma_lines[dma.staging.front()];
            size_t row_remain=d.lines-li.col;
            size_t can=std::min<size_t>(std::min<size_t>(4,dma.staging.size()),row_remain);
            bool last_chunk = (dma.write_seq+can>=dma.desc_end) || (can>=row_remain);
            if((can>=4 || last_chunk || dma.staging.size()>=8) && (dma.wr_txn<0 || ext_txns[size_t(dma.wr_txn)].done) && fabric_can_write()){
                int tid=fabric_admit(true); dma.wr_txn=tid; fabric_wptr=0;
                for(size_t i=0;i<can;i++){
                    U seq=dma.staging.front(); dma.staging.pop_front();
                    Req r; r.kind=RK_DMAREAD; r.dma_seq=seq; r.line=dma_lines[seq].dst/32u;
                    fabric_add_line(tid,r.line,r);
                }
            }
        }
    }
    // descriptor completion
    if(dma.write_seq>=dma.desc_end && dma.read_seq>=dma.desc_end){
        if(dma.desc_idx+1>=dmas.size()){ dma.phase=3; }
        else {
            dma.desc_idx++;
            dma.desc_base=dma_desc_base[dma.desc_idx];
            dma.desc_end = (dma.desc_idx+1<dmas.size())? dma_desc_base[dma.desc_idx+1] : dma_lines.size();
            dma.read_seq=dma.desc_base; dma.write_seq=dma.desc_base; dma.stage_next=dma.desc_base;
            dma.staging.clear(); dma.local_wr_pending=false;
            dma.phase=0; dma.ready_cycle=cycle+K_DMA_DESC_GAP;
        }
        bump();
    }
}
inline void Sim::step_local_banks(){
    for(int ei=0;ei<2;ei++){
        Engine& e=eng[size_t(ei)];
        if(e.phase==1 && !e.direct_q.empty() && !e.direct_head_submitted && cycle>=e.direct_q.front().second){
            const PixelInfo& pi=pix_at(ei,e.desc_idx,e.direct_q.front().first);
            LocalJob j; j.cls=2+ei; j.kind=1; j.eng=ei; j.dma_seq=U(e.direct_q.front().first);
            local_q[(pi.out_addr>>5)&1u].push_back(j);
            e.direct_head_submitted=true; bump();
        }
    }
    for(int b=0;b<2;b++){
        auto& q=local_q[size_t(b)];
        if(q.empty()) continue;
        int chosen=-1; int chosen_cls=-1;
        for(int iter=0;iter<5 && chosen<0;iter++){
            int cls=(local_rr[size_t(b)]+iter)%5;
            for(size_t i=0;i<q.size();i++) if(q[i].cls==cls){ chosen=int(i); chosen_cls=cls; break; }
        }
        if(chosen<0){ chosen=0; chosen_cls=q[0].cls; }
        LocalJob job=q[size_t(chosen)];
        q.erase(q.begin()+chosen);
        local_rr[size_t(b)]=chosen_cls+1;
        busy(); bump();
        if(job.kind==0){
            schedule(job.req,1);
        } else if(job.kind==1){
            Engine& e=eng[size_t(job.eng)];
            const PixelInfo& pi=pix_at(job.eng,e.desc_idx,job.dma_seq);
            retire(job.eng,pi.k,pi.crc_after);
            e.pixels_retired_total++;
            if(!e.direct_q.empty()) e.direct_q.pop_front();
            e.direct_head_submitted=false;
            if(e.direct_q.empty() && e.pix>=cdesc(e).pixels.size()) finish_scanner_descriptor(e);
        } else if(job.kind==2){
            U seq=job.dma_seq;
            retire(2,8,dma_lines[seq].crc_after);
            if(!dma.staging.empty() && dma.staging.front()==seq) dma.staging.pop_front();
            dma.write_seq++;
            dma.local_wr_pending=false;
            dma.wr_busy_until=cycle+U(K_DMA_WR_CHAN);
        }
    }
}
inline void Sim::step_cache(){
    for(int bank=0;bank<2;bank++){
        bool bank_used=false;
        if(!miss_q[size_t(bank)].empty()){
            Miss& mf=misses[size_t(miss_q[size_t(bank)].front())];
            if(mf.filled && cycle>=mf.recycle_until){ miss_q[size_t(bank)].pop_front(); bump(); }
        }
        // fill
        if(!miss_q[size_t(bank)].empty()){
            int mid=miss_q[size_t(bank)].front();
            Miss& m=misses[size_t(mid)];
            if(m.data_ready && !m.done){
                U set=m.line&63u; U tag=m.line>>6;
                int way=cache_find_way(m.line);
                if(way<0){
                    while(true){
                        int cand=-1;
                        for(int w=0;w<4;w++){ if(!cache[set][w].valid || cache[set][w].state==3){ cand=w; break; } }
                        if(cand>=0){ way=cand; break; }
                        for(int w=0;w<4;w++) if(cache[set][w].state<3) cache[set][w].state++;
                    }
                    CacheLine& cl=cache[set][size_t(way)];
                    cl.valid=true; cl.tag=tag;
                    cl.owner=int8_t(m.waiters.empty()?0:m.waiters[0].eng);
                    cl.shared=false;
                    bool any_gather=false;
                    for(auto& wreq:m.waiters){ if(wreq.eng!=cl.owner) cl.shared=true; if(wreq.gather_origin) any_gather=true; }
                    cl.state = any_gather?3:(cl.shared?1:2);
                }
                for(auto& wreq:m.waiters) schedule(wreq, (m.line*32u>=0x10000u && wreq.kind==RK_ROB && wreq.chan==CH_ACT)?0:((m.line*32u>=0x10000u)?5:4));
                m.done=true;
                if(m.line*32u>=0x10000u && cycle<m.recycle_until){ m.filled=true; }
                else miss_q[size_t(bank)].pop_front();
                bank_used=true; busy(); bump();
            }
        }
        // lookup
        bool hit_blocked=false;
        if(!cache_lookup_q[size_t(bank)].empty() && !miss_q[size_t(bank)].empty()){
            const Miss& mf=misses[size_t(miss_q[size_t(bank)].front())];
            if(mf.submitted && !mf.data_ready && cache_lookup_q[size_t(bank)].front().line!=mf.line) hit_blocked=true;
        }
        if(!bank_used && !hit_blocked && !cache_lookup_q[size_t(bank)].empty()){
            Req r=cache_lookup_q[size_t(bank)].front(); cache_lookup_q[size_t(bank)].pop_front();
            int way=cache_find_way(r.line);
            if(way>=0){
                U set=r.line&63u; CacheLine& cl=cache[set][size_t(way)];
                if(!r.gather_origin) cl.state=0;
                if(r.eng!=cl.owner) cl.shared=true;
                schedule(r,U(K_CACHE_HIT_LAT));
            } else {
                int mid=cache_miss_for(r.line,bank);
                if(mid>=0) misses[size_t(mid)].waiters.push_back(r);
                else {
                    Miss nm; nm.line=r.line; nm.bank=bank; nm.waiters.push_back(r);
                    misses.push_back(std::move(nm));
                    miss_q[size_t(bank)].push_back(int(misses.size())-1);
                }
            }
            busy(); bump();
        }
        // source submission for active miss
        if(!miss_q[size_t(bank)].empty()){
            int mid=miss_q[size_t(bank)].front();
            Miss& m=misses[size_t(mid)];
            if(!m.submitted && !m.done && !m.filled){
                U addr=m.line*32u;
                if(addr<0x10000u){
                    BackJob j; j.kind=0; j.service=K_BACK_SERVICE_R;
                    j.req.kind=RK_MISS; j.req.miss_id=mid; j.req.line=m.line;
                    back_q.push_back(j); m.submitted=true; bump();
                } else if(fabric_can_read() && !(fabric_rptr==1 && dma_wants_read())){
                    int tid=fabric_admit(false);
                    if(dma_wants_read()) fabric_rptr=1;
                    Req r; r.kind=RK_MISS; r.miss_id=mid; r.line=m.line;
                    fabric_add_line(tid,m.line,r);
                    m.submitted=true; m.recycle_until=cycle+U(K_EXT_MISS_RECYCLE); bump();
                }
            }
        }
    }
}
inline void Sim::step_backing(){
    if(back_busy && cycle>=back_finish){
        back_busy=false; busy(); bump();
    }
    if(!back_busy && !back_q.empty()){
        back_active=back_q.front(); back_q.pop_front();
        back_busy=true; back_finish=cycle+U(back_active.service); bump();
        schedule(back_active.req,U(back_active.service+(back_active.kind==1?1:0)));
    }
}
inline void Sim::start_ext_setups(){
    for(int b=0;b<4;b++){
        if(ext_bank_reserved[size_t(b)] || cycle<ext_bank_busy_until[size_t(b)]) continue;
        int found_t=-1; size_t found_l=0;
        for(size_t ti=0;ti<ext_txns.size() && found_t<0;ti++){
            ExtTxn& t=ext_txns[ti]; if(t.done) continue;
            for(size_t li=0;li<t.lines.size();li++){
                ExtLine& el=t.lines[li];
                if(el.setup_state!=0) continue;
                if(el.bank!=b) continue;
                bool prev_ok=true;
                for(size_t pj=0;pj<li;pj++) if(t.lines[pj].setup_state==0) prev_ok=false;
                if(!prev_ok) continue;
                found_t=int(ti); found_l=li; break;
            }
        }
        if(found_t>=0){
            ExtTxn& t=ext_txns[size_t(found_t)];
            ExtLine& el=t.lines[found_l];
            int wake_extra=0;
            if(cycle>=ext_bank_last_end[size_t(b)] && (cycle-ext_bank_last_end[size_t(b)])>=U(K_EXT_SLEEP_IDLE)){
                ext_open_page[size_t(b)]=-1; wake_extra=K_EXT_WAKE;
            }
            int dur = (ext_open_page[size_t(b)]==int32_t(el.page)?K_EXT_SETUP_HIT : ext_open_page[size_t(b)]<0?K_EXT_SETUP_EMPTY : K_EXT_SETUP_CONF) + wake_extra;
            if(found_l>0 && (el.line%4u)==0 && t.lines[found_l-1].line+1==el.line) dur+=K_EXT_SPLIT;
            el.setup_state=1; el.setup_ready=cycle+U(dur);
            ext_bank_reserved[size_t(b)]=true;
            ext_bank_seen[size_t(b)]=true;
            ext_open_page[size_t(b)]=int32_t(el.page);
            bump();
        }
    }
}
inline void Sim::step_external(){
    if(bus_active && cycle>=bus_finish){
        ExtTxn& t=ext_txns[size_t(bus_txn)];
        ExtLine& el=t.lines[bus_line];
        el.bus_done=true;
        ext_bank_reserved[size_t(el.bank)]=false;
        ext_bank_busy_until[size_t(el.bank)] = cycle + (t.is_write?U(K_EXT_WREC):0u);
        ext_bank_last_end[size_t(el.bank)] = ext_bank_busy_until[size_t(el.bank)];
        if(!t.is_write){ if(el.req.kind==RK_DMAREAD) complete_req(el.req); else if(el.req.kind!=RK_MISS) schedule(el.req,1); }
        else if(el.req.kind==RK_SKID && el.req.skid_id>=0) schedule(el.req,1);
        else if(t.is_write && el.req.kind==RK_DMAREAD){ retire(2,8,dma_lines[el.req.dma_seq].crc_after); dma.write_seq++; }
        busy(); bump();
        bool all=true; for(auto& l:t.lines) if(!l.bus_done) all=false;
        if(all && !t.done){ t.done=true; ext_active--; }
        bus_active=false;
    }
    start_ext_setups();
    // bus start
    if(!bus_active && cycle>=bus_turn_ready){
        int found_t=-1; size_t found_l=0; int found_dir=-1;
        for(int pass=0;pass<1 && found_t<0;pass++){
            for(size_t ti=0;ti<ext_txns.size();ti++){
                ExtTxn& t=ext_txns[ti]; if(t.done) continue;
                int want_dir = t.is_write?1:0;
                size_t li=0;
                while(li<t.lines.size() && t.lines[li].bus_done) li++;
                if(li>=t.lines.size()) continue;
                ExtLine& el=t.lines[li];
                if(el.bus_started) continue;
                if(el.setup_state==1 && el.setup_ready<=cycle){ found_t=int(ti); found_l=li; found_dir=want_dir; break; }
            }
        }
        if(found_t>=0){
            if(bus_dir>=0 && found_dir!=bus_dir){
                bus_dir=found_dir; bus_turn_ready=cycle+U(K_EXT_TURN);
            } else {
                bus_dir=found_dir; bus_active=true; bus_txn=found_t; bus_line=found_l;
                ext_txns[size_t(found_t)].lines[found_l].bus_started=true;
                bus_finish=cycle+4; bump();
                if(!ext_txns[size_t(found_t)].is_write && ext_txns[size_t(found_t)].lines[found_l].req.kind==RK_MISS) schedule(ext_txns[size_t(found_t)].lines[found_l].req,4);
            }
        }
    }
}
inline void Sim::step_activity(){
    int lanes=eng[0].lanes_this_cycle+eng[1].lanes_this_cycle+vec_lanes_this_cycle;
    activity += lanes - K_ACT_COOL;
    if(activity<0) activity=0;
    if(activity>1023) activity=1023;
    if(throttle_tier==0 && activity>K_ACT_T1) throttle_tier=1;
    else if(throttle_tier==1){ if(activity>K_ACT_T2) throttle_tier=2; else if(activity<K_ACT_T1_EXIT) throttle_tier=0; }
    else if(throttle_tier==2 && activity<K_ACT_T2_EXIT) throttle_tier=1;
    throttle_phase++;
    for(int ei=0;ei<2;ei++){
        Engine& e=eng[size_t(ei)];
        if(e.phase==1 && !e.beat_this_cycle){
            e.mac_idle++;
            if(e.mac_idle>=K_WAKE_IDLE) e.mac_asleep=true;
        }
    }
}
inline bool Sim::all_done(){
    // expected counts check via cnt done by caller totals not needed: ensure scanners finished and queues drained
    for(int ei=0;ei<2;ei++){
        Engine& e=eng[size_t(ei)];
        if(!eng_desc[size_t(ei)].empty() && e.phase!=3) return false;
        if(!e.pipe.empty() || !e.skid.empty() || !e.acc_q.empty()) return false;
        if(e.direct_pending) return false;
        // all pixels retired?
        uint64_t total_pix=0; for(auto& dd: eng_desc[size_t(ei)]) total_pix+=dd.pixels.size();
        if(e.pixels_retired_total<total_pix) return false;
    }
    if(!dmas.empty() && dma.phase!=3) return false;
    if(!comp_fifo.empty() || !vec_q.empty() || vec_busy) return false;
    for(auto& ch:chain) if(ch.has) return false;
    if(!skid_out.empty()) return false;
    if(!back_q.empty() || back_busy) return false;
    if(!local_q[0].empty() || !local_q[1].empty()) return false;
    if(ext_active>0 || bus_active) return false;
    if(!miss_q[0].empty() || !miss_q[1].empty()) return false;
    if(!cache_lookup_q[0].empty() || !cache_lookup_q[1].empty()) return false;
    if(!completions.empty()) return false;
    for(auto& bk:acc_banks) if(bk.busy) return false;
    for(int b=0;b<4;b++) if(cycle<ext_bank_busy_until[size_t(b)]) return false;
    if(any_busy_ever && cycle<=last_busy_cycle) return false;
    return true;
}
inline SimOut Sim::run(){
    bool has_work = !eng_desc[0].empty() || !eng_desc[1].empty() || !dmas.empty();
    if(!has_work){ out.done=true; out.total=0; return out; }
    bool finished=false;
    cycle=0;
    while(cycle<limit){
        fabric_read_admit_used=false; fabric_write_admit_used=false;
        cache_lookup_reserved={false,false};
        apply_completions();
        for(int ei=0;ei<2;ei++){
            Engine& e=eng[size_t(ei)];
            if(e.phase==2 && e.pixels_retired_total>=e.drain_target){ e.phase=0; e.ready_cycle=cycle+1; }
            if(e.phase==0 && cycle>=e.ready_cycle && e.desc_idx<eng_desc[size_t(ei)].size()) start_descriptor(e);
        }
        for(int ei=0;ei<2;ei++) step_scanner(eng[size_t(ei)]);
        step_acc_banks();
        step_completion();
        step_chain_vec();
        step_skid_out();
        for(int ei=0;ei<2;ei++) step_inspection(eng[size_t(ei)]);
        for(int ei=0;ei<2;ei++) step_decoder(eng[size_t(ei)]);
        for(int ei=0;ei<2;ei++) step_fetchers(eng[size_t(ei)]);
        step_read_ports();
        step_cache();
        step_backing();
        step_external();
        step_dma();
        start_ext_setups();
        step_local_banks();
        step_activity();
        if(all_done()){ out.done=true; out.total=cycle+1; finished=true; break; }
        if(cycle>20000 && cycle-last_progress_cycle>20000) break;
        cycle++;
    }
    if(!finished){ out.done=false; out.total=limit; }
    out.counts=cnt; out.crcs=crc_rep;
    std::sort(ckraw.begin(), ckraw.end(), [](const CkRaw& a,const CkRaw& b){
        if(a.time!=b.time) return a.time<b.time;
        if(a.eng!=b.eng) return a.eng<b.eng;
        return a.seq<b.seq;
    });
    std::array<U,3> last_t{0,0,0};
    for(auto& c: ckraw){
        if(c.time>out.total) continue;
        DeviceVp::Ckpt ck; ck.eng=U(c.eng); ck.idx=c.idx; ck.delta=c.time-last_t[size_t(c.eng)]; ck.crc=c.crc;
        if(ck.delta==0) ck.delta=1;
        last_t[size_t(c.eng)]=c.time;
        out.ckpts.push_back(ck);
    }
    return out;
}

} // namespace

DeviceVp::DeviceVp(sc_core::sc_module_name name): sc_module(name), mem(MEMSIZE,0) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}
void DeviceVp::reset_state(){
    std::fill(mem.begin(), mem.end(), 0);
    tiles[0].clear(); tiles[1].clear(); dmas.clear();
    status=0; total=0; counts={}; crcs={}; ckpts.clear();
    max_cycles=2000000;
}

void DeviceVp::run_device(){
    // Build pixel and line streams (functional)
    std::array<std::vector<DescData>,2> eng_desc;
    for(int e=0;e<2;e++){
        std::array<int32_t,16> pal{0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};
        U epoch=0; (void)epoch;
        Crc crc;
        for(size_t di=0; di<tiles[e].size(); di++){
            const TileDesc& d = tiles[e][di];
            DescData dd; dd.d=d; dd.epoch_start=epoch;
            U npix=d.h*d.w; U taps=npix*d.k;
            // compressed decoder / reused kernel
            CompDec dec; dec.mem=&mem; dec.base=d.wt; dec.pal=&pal; dec.epoch=epoch; dec.packets=&dd.packets;
            std::vector<std::array<int32_t,4>> kernel;
            std::vector<uint8_t> kernel_kind, kernel_pop;
            std::vector<U> kernel_line;
            if(d.reuse && d.comp){
                for(U t=0;t<d.k;t++){ auto v=dec.next(); kernel.push_back(v); kernel_kind.push_back(uint8_t(dec.last_kind)); kernel_pop.push_back(uint8_t(dec.last_pop)); kernel_line.push_back(dec.packet_line); }
                epoch=dec.epoch;
            }
            for(U p=0;p<npix;p++){
                PixelInfo pi; pi.k=d.k; pi.desc_idx=U(di); pi.pixel_in_desc=p; pi.direct=d.direct; pi.post=d.post; pi.ostride=d.ostride;
                pi.out_addr=d.out+4*p*d.ostride;
                U r = d.w? p/d.w:0; U c = d.w? p%d.w:0;
                uint32_t acc=0;
                for(U t=0;t<d.k;t++){
                    U j=p*d.k+t;
                    std::array<int32_t,4> av{0,0,0,0}, wv{0,0,0,0};
                    TapInfo ti;
                    // activation
                    bool skip_fetch=false;
                    U act_addr=0;
                    if(d.gather){
                        U ia=d.idx+2*j;
                        ti.idx_line=ia/32;
                        U raw = (ia+1<MEMSIZE)? (U(mem[ia]) | (U(mem[ia+1])<<8)) : 0;
                        if(raw==0xffff){ skip_fetch=true; }
                        else act_addr=d.act+4*(r*d.astride + (raw&0xfffu));
                    } else {
                        act_addr=d.act+4*(r*d.astride + c*d.k + t);
                    }
                    if(!skip_fetch){
                        ti.act_line=act_addr/32; ti.act_addr=act_addr;
                        for(int i=0;i<4;i++) av[i]= (act_addr+i<MEMSIZE)? sbyte(mem[act_addr+i]) : 0;
                    }
                    // weight
                    uint8_t wkind=0, wpop=0;
                    if(d.comp){
                        if(d.reuse){ wv=kernel[t]; wkind=kernel_kind[t]; wpop=kernel_pop[t]; ti.wt_line=kernel_line[t]; }
                        else { wv=dec.next(); wkind=uint8_t(dec.last_kind); wpop=uint8_t(dec.last_pop); ti.wt_line=dec.packet_line; }
                    } else {
                        U wa=d.wt+4*(d.reuse? t : j);
                        ti.wt_line=wa/32;
                        for(int i=0;i<4;i++) wv[i]= (wa+i<MEMSIZE)? sbyte(mem[wa+i]) : 0;
                    }
                    (void)taps;
                    int32_t sum=0; int both=0; bool az=true,wz=true;
                    for(int i=0;i<4;i++){ if(av[i]) az=false; if(wv[i]) wz=false; if(av[i] && wv[i]) both++; sum += av[i]*wv[i]; }
                    acc += uint32_t(sum);
                    ti.both=uint8_t(both); ti.act_vec_zero=az?1:0; ti.wt_vec_zero=wz?1:0;
                    pi.taps.push_back(ti); pi.wt_kind.push_back(wkind); pi.wt_sbm_pop.push_back(wpop);
                    if(both) pi.any_nz=true;
                }
                U value;
                if(d.post==0){ value=acc; }
                else {
                    int32_t sacc = int32_t(acc);
                    int32_t s = sacc + (int32_t(d.ch ^ 0x15u) - 32);
                    int32_t q = s<0?0:(s>>2);
                    if(d.post==2 && q>255) q=255;
                    value=uint32_t(q);
                }
                pi.value=value;
                crc.word(value); pi.crc_after=crc.report();
                dd.pixels.push_back(std::move(pi));
            }
            if(d.comp) epoch=dec.epoch;
            dd.epoch_after=epoch;
            eng_desc[e].push_back(std::move(dd));
        }
    }
    // DMA lines
    std::vector<LineInfo> lines;
    {
        Crc crc;
        for(size_t di=0; di<dmas.size(); di++){
            const DmaDesc& d=dmas[di];
            U lidx=0;
            for(U r=0;r<d.rows;r++) for(U l=0;l<d.lines;l++,lidx++){
                LineInfo li; li.desc_idx=U(di); li.line_in_desc=lidx; li.row=r; li.col=l;
                li.src=d.src+32*(r*d.sstride+l); li.dst=d.dst+32*(r*d.dstride+l);
                for(U i=0;i<32;i++){ uint8_t b=(li.src+i<MEMSIZE)?mem[li.src+i]:0; crc.byte(b); }
                li.crc_after=crc.report();
                lines.push_back(li);
            }
        }
    }

    {
        Sim sim(eng_desc, dmas, lines, max_cycles);
        SimOut o=sim.run();
        status=o.done?1u:2u; total=o.total; counts=o.counts; crcs=o.crcs; ckpts=o.ckpts;
    }
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay){
    auto cmd=tx.get_command();
    uint64_t addr=tx.get_address();
    unsigned char* ptr=tx.get_data_ptr();
    U len=tx.get_data_length();
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
    if(cmd==tlm::TLM_WRITE_COMMAND){
        if(addr < MEMSIZE){
            U n=std::min<U>(len, MEMSIZE-U(addr));
            std::memcpy(&mem[size_t(addr)], ptr, n);
            return;
        }
        if(addr==CTRL){
            U v=rd32(ptr);
            if(v & 2u){ reset_state(); }
            else if(v & 1u){
                run_device();
                delay += sc_core::sc_time(total, sc_core::SC_NS);
            }
            return;
        }
        if(addr==CTRL+4){ max_cycles=rd32(ptr); return; }
        if(addr==CTRL+0x20 || addr==CTRL+0x40){
            int e = addr==CTRL+0x20?0:1;
            TileDesc d;
            d.act=rd32(ptr); d.wt=rd32(ptr+4); d.idx=rd32(ptr+8); d.out=rd32(ptr+12);
            U v=rd32(ptr+16); d.h=v>>24; d.w=(v>>16)&255; d.k=(v>>8)&255; d.ch=v&255;
            U s=rd32(ptr+20); d.ostride=s>>16; d.astride=s&0xffff;
            U f=rd32(ptr+24);
            d.comp=f&1; d.gather=f&2; d.reuse=f&4; d.bypass=f&8; d.direct=f&16; d.post=(f>>5)&3;
            tiles[e].push_back(d);
            return;
        }
        if(addr==CTRL+0x60){
            DmaDesc d; d.src=rd32(ptr); d.dst=rd32(ptr+4);
            U v=rd32(ptr+8); d.rows=v>>16; d.lines=v&0xffff;
            U s=rd32(ptr+12); d.dstride=s>>16; d.sstride=s&0xffff;
            dmas.push_back(d);
            return;
        }
    } else if(cmd==tlm::TLM_READ_COMMAND){
        if(addr==CTRL+0x100){
            std::array<U,12> s{};
            s[0]=status; s[1]=total; s[2]=counts[0]; s[3]=counts[1]; s[4]=counts[2];
            s[5]=crcs[0]; s[6]=crcs[1]; s[7]=crcs[2]; s[8]=U(ckpts.size());
            for(U i=0;i<len && i<48;i+=4) wr32(ptr+i, s[i/4]);
            return;
        }
        if(addr>=CTRL+0x1000){
            U n=U((addr-(CTRL+0x1000))/16);
            std::array<U,4> s{0,0,0,0};
            if(n<ckpts.size()) s={ckpts[n].eng, ckpts[n].idx, ckpts[n].delta, ckpts[n].crc};
            for(U i=0;i<len && i<16;i+=4) wr32(ptr+i, s[i/4]);
            return;
        }
    }
    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
