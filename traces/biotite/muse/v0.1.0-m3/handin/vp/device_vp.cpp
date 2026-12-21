#include "device_vp.h"
#include <cstddef>
#include <memory>

namespace {
std::uint32_t load_le32(const std::uint8_t* p) {
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
         (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}
void store_le32(std::uint8_t* p, std::uint32_t v) {
  p[0] = std::uint8_t(v);
  p[1] = std::uint8_t(v >> 8);
  p[2] = std::uint8_t(v >> 16);
  p[3] = std::uint8_t(v >> 24);
}
}


// ---- Cycle timing simulator (v1) ----
#include <algorithm>
#include <deque>
#include <limits>
#include <vector>
namespace {
constexpr int kInf = std::numeric_limits<int>::max()/4;
std::uint32_t rotl32(std::uint32_t x,int r){ return (x<<r)|(x>>(32-r)); }
int byte_len_abs(std::uint32_t v){
  if(v==0) return 0;
  std::uint32_t mag = (v & 0x80000000u) ? (std::uint32_t)(-(std::int64_t)(std::int32_t)v) : v;
  int bits=0; std::uint32_t m=mag; while(m){bits++; m>>=1;}
  return std::max(1,(bits+7)/8);
}
struct SimOp{
  int stream=0; int mode=0; std::uint32_t dst=0; std::uint32_t operand_raw=0; std::int32_t imm=0;
  std::uint32_t col=0; std::uint32_t val=0; int tag=0; bool is_final=false; bool is_empty=false; int row_id=0;
  int dispatch_cycle=-1; int operand_ready=kInf; bool gather_waiting=false; bool gather_inflight=false;
  int exec_start=-1; int exec_end=kInf; bool retired=false; int mshr=-1; bool replay=false;
  bool needs_gather() const { return !is_empty && val!=0 && (mode==0 || mode==1); }
};
struct CacheLine{ bool valid=false; bool dirty=false; int owner=0; std::uint32_t line=0; std::array<std::uint32_t,4> data{}; bool reserved=false; };
struct VBEntry{ std::uint32_t line=0; bool dirty=false; std::array<std::uint32_t,4> data{}; };
struct DramReq{
  int seq=0; int kind=0; //0 fill 1 wb 2 store
  std::uint32_t addr=0; std::uint32_t line=0; int bank=0; int row=0; int arrival=0; int burst=8;
  int mshr=-1; int stream=0; int prep_since=-1; std::uint32_t store_addr=0; std::uint32_t store_data=0;
  std::array<std::uint32_t,4> data{}; int completion=kInf; bool started=false; bool done=false;
};
struct MSHR{ bool active=false; std::uint32_t line=0; int set=0; int way=0; std::vector<SimOp*> waiters; DramReq* req=nullptr; bool upd_dirty=false; bool is_prefetch=false; int pf_stream=0; };
struct StoreEnt{ std::uint32_t addr=0; std::uint32_t data=0; DramReq* req=nullptr; };
} // namespace

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_core::sc_module(name), sock("sock") {
  sock.register_b_transport(this, &DeviceVP::b_transport);
}

void DeviceVP::reset_execution(bool clear_config) {
  status_ = 0;
  total_ops_ = 0;
  last_cycles_ = 0;
  digest_ = {};
  pending_checkpoints_.clear();
  checkpoint_shadow_ = {};
  if (clear_config) stream_regs_ = {};
}


void DeviceVP::execute_start(std::uint32_t& cycles) {
  pending_checkpoints_.clear(); checkpoint_shadow_={}; digest_={}; total_ops_=0;
  // Build ops
  struct RowInfo{int mode=0; std::uint32_t dst=0; int nnz=0; int ent_off=0;};
  std::array<std::vector<SimOp>,2> ops_store;
  std::array<std::vector<SimOp*>,2> all_ops;
  auto csr_word=[&](int s, unsigned idx)->std::uint32_t{
    if(idx>=8192) return 0;
    const std::uint8_t* base = (s==0? csr0_.data(): csr1_.data());
    return load_le32(base+4*idx);
  };
  for(int s=0;s<2;s++){
    std::uint32_t row_base=stream_regs_[s*3+0], num_rows=stream_regs_[s*3+1], ent_base=stream_regs_[s*3+2];
    if(num_rows>4096) num_rows=4096;
    std::vector<RowInfo> rows;
    // first pass rows to know counts? directly append
    for(std::uint32_t r=0;r<num_rows;r++){
      unsigned hi_idx = 2*(row_base+r)+1; unsigned lo_idx=2*(row_base+r);
      std::uint32_t lo=csr_word(s,lo_idx), hi=csr_word(s,hi_idx);
      RowInfo ri; ri.mode=(lo>>17)&3; ri.dst=lo&0x1ffffu; ri.nnz=hi&0xffffu; ri.ent_off=(hi>>16)&0xffffu;
      if(ri.nnz==0){
        SimOp op; op.stream=s; op.mode=ri.mode; op.dst=ri.dst; op.is_empty=true; op.is_final=true; op.row_id=(int)r;
        ops_store[s].push_back(op);
      } else {
        for(int k=0;k<ri.nnz;k++){
          unsigned ei = ent_base + ri.ent_off + k;
          std::uint32_t elo=csr_word(s,2*ei), ehi=csr_word(s,2*ei+1);
          SimOp op; op.stream=s; op.mode=ri.mode; op.dst=ri.dst; op.operand_raw=elo&0x1ffffu; op.tag=(elo>>17)&31; op.val=ehi; op.is_final=(k==ri.nnz-1); op.row_id=(int)r;
          if(ri.mode==2){ std::int32_t imm=(std::int32_t)(op.operand_raw<<15)>>15; op.imm=imm; }
          else op.col=op.operand_raw;
          ops_store[s].push_back(op);
        }
      }
    }
  }
  for(int s=0;s<2;s++) for(auto &op: ops_store[s]) all_ops[s].push_back(&op);
  std::uint32_t total_expected = (std::uint32_t)(ops_store[0].size()+ops_store[1].size());
  // architectural and dram memory
  std::vector<std::uint32_t> arch(131072), dram(131072);
  for(int i=0;i<131072;i++){ std::uint32_t v=load_le32(data_.data()+4*i); arch[i]=v; dram[i]=v; }
  // Timing params
  const int HIT_LAT=3, FWD_LAT=3, VB_LAT=3, BYPASS_LAT=1;
  const int T_RCD=3, T_RP=3, CAS_LAT=3, FILL_RETURN=5, SCHED_LEAD=1, IDLE_CLOSE=24, DRAM_AGE=16; const int REF_PERIOD=1024, REF_PHASE=1300, REF_RFC=14;
  const int BURST_LINE=8, BURST_STORE=2; const int PRE_QTHRESH=2;
  // Cache
  CacheLine cache[32][4]; std::uint8_t plru[32]={};
  auto plru_touch=[&](int set,int way){
    // bits: b0 root bit0, b1 pair01 bit1, b2 pair23 bit2; bit means victim is right member
    std::uint8_t b=plru[set];
    if(way<2){ b |= 1u; if(way==0) b|=(1u<<1); else b&=~(1u<<1); }
    else { b &= ~1u; if(way==2) b|=(1u<<2); else b&=~(1u<<2); }
    plru[set]=b;
  };
  auto plru_victim=[&](int set)->int{
    std::uint8_t b=plru[set];
    if((b&1u)==0) return ((b>>1)&1)?1:0; else return ((b>>2)&1)?3:2;
  };
  std::deque<VBEntry> vb;
  std::deque<DramReq*> wb_queue; // requests already created
  std::vector<std::unique_ptr<DramReq>> req_pool;
  auto new_req=[&]()->DramReq*{ req_pool.emplace_back(new DramReq()); return req_pool.back().get(); };
  std::deque<DramReq*> fill_queue;
  std::array<std::deque<DramReq*>,2> store_req_queue;
  MSHR mshrs[4];
  struct TrainEnt{ bool valid=false; int tag=0; int stream=0; std::uint32_t last_line=0; int stride=0; int conf=0; };
  TrainEnt train[8];
  struct PendPF{ std::uint32_t line=0; int stream=0; int earliest=0; };
  std::deque<PendPF> pending_pf;
  std::vector<std::pair<std::uint32_t,int>> pf_reserved; // (line, install_seq)
  int fill_install_seq=0; const int PF_DROP_K=4;
  bool pf_set_mark[32]={};
  auto pf_clear_line=[&](std::uint32_t line){
    pf_set_mark[line&31]=false;
    pf_reserved.erase(std::remove_if(pf_reserved.begin(),pf_reserved.end(),[&](auto &pr){return pr.first==line;}),pf_reserved.end());
  };
  auto pf_train=[&](SimOp* op, std::uint32_t line, int t){
    int idx=op->tag & 7; TrainEnt &te=train[idx];
    if(!te.valid || te.tag!=op->tag || te.stream!=op->stream){ te.valid=true; te.tag=op->tag; te.stream=op->stream; te.last_line=line; te.stride=0; te.conf=0; return; }
    if(line==te.last_line) return;
    int delta=(int)line-(int)te.last_line;
    if(delta==te.stride && te.stride!=0) te.conf++; else {te.stride=delta; te.conf=1;}
    te.last_line=line;
    if(te.conf>=2 && te.stride>=-8 && te.stride<=7 && te.stride!=0){
      std::uint32_t pred=(std::uint32_t)((int)line+te.stride);
      if(pred < 32768){
        // reservations total limit 4 & per-set mark
        int active_pf=0; for(int i=0;i<4;i++) if(mshrs[i].active && mshrs[i].is_prefetch) active_pf++;
        if(!pf_set_mark[pred&31] && (int)pending_pf.size()+active_pf+(int)pf_reserved.size()<4){
          pf_set_mark[pred&31]=true;
          pending_pf.push_back({pred,op->stream,t+2});
        }
      }
    }
  };
  auto mshr_can_merge=[&](MSHR &m, SimOp* cand)->bool{
    int slots=0; std::uint32_t ucol[16]; int ucnt[16][2]={}; int nu=0;
    for(SimOp* w: m.waiters){
      int ui=-1; for(int i=0;i<nu;i++) if(ucol[i]==w->col) ui=i;
      if(ui<0){ ui=nu++; ucol[ui]=w->col; ucnt[ui][0]=ucnt[ui][1]=0; }
      if(ucnt[ui][1-w->stream]>0) ucnt[ui][1-w->stream]--; else { slots++; ucnt[ui][w->stream]++; }
    }
    for(int i=0;i<nu;i++) if(ucol[i]==cand->col && ucnt[i][1-cand->stream]>0) return true;
    return slots<4;
  };
  auto mshr_paired=[&](MSHR &m, SimOp* cand)->bool{ for(SimOp* w: m.waiters) if(w->col==cand->col && w->stream!=cand->stream) return true; return false; };
  // per stream state
  struct StreamState{
    size_t fetch_op_idx=0; // we prebuilt ops, but fetch must emulate headers: use row boundaries
    // We'll generate fetch via pointer over ops and need_header flag based on row changes
    bool need_header=true; int cur_row=-1;
    std::deque<SimOp*> fifo;
    std::deque<SimOp*> rob;
    int exec_free=0; SimOp* exec_next=nullptr; size_t exec_ptr=0; // index into all_ops for next to start exec (in order)
    std::deque<StoreEnt> store_buf; int store_credit=0;
    std::uint32_t acc=0; int rob_occ=0; SimOp* issued=nullptr;
  };
  StreamState st[2];
  int gather_resident=0; int gres[2]={0,0};
  std::vector<SimOp*> gather_wait; // dispatched gather ops waiting grant, in dispatch order
  int cache_port_free=0;
  // DRAM banks
  int bank_open[4]; int bank_ready[4]; int bank_last[4]; int bank_pre_earliest[4]; int bank_act[4]; int bank_pre_slow[4]={0,0,0,0};
  for(int i=0;i<4;i++){bank_open[i]=-1; bank_ready[i]=0; bank_last[i]=-1000000; bank_pre_earliest[i]=0; bank_act[i]=-1000000;}
  int bus_free=0; int req_seq=0; int last_burst_dir=-1; int ref_due=REF_PHASE; int ref_oldest_due=0; int ref_debt=0; bool ref_closing=false; int ref_timer=0;
  std::vector<DramReq*> window;
  std::vector<DramReq*> inflight_bursts;
  auto make_dram_req=[&](int kind, std::uint32_t word_addr, int t)->DramReq*{
    DramReq* rq=new_req(); rq->seq=req_seq++; rq->kind=kind; rq->addr=word_addr; rq->line=word_addr>>2;
    rq->bank=(word_addr>>15)&3; rq->row=(word_addr>>8)&0x7f; rq->arrival=t;
    rq->burst=(kind==2?BURST_STORE:(kind==1?16:BURST_LINE));
    return rq;
  };
  auto wbb_occupied=[&]()->int{ int n=(int)wb_queue.size(); for(DramReq* rq: window) if(rq->kind==1) n++; for(DramReq* rq: inflight_bursts) if(rq->kind==1) n++; return n; };
  auto can_allocate=[&](int set)->bool{
    for(int w=0;w<4;w++) if(!cache[set][w].valid && !cache[set][w].reserved) return true;
    int way=plru_victim(set);
    if(cache[set][way].reserved){ int alt=-1; for(int w=0;w<4;w++) if(!cache[set][w].reserved) alt=w; if(alt<0) return false; way=alt; }
    if(!cache[set][way].valid) return true;
    if((int)vb.size()<4) return true;
    if(!vb.front().dirty) return true;
    return wbb_occupied()<4;
  };
  std::uint32_t retired_total=0; std::uint32_t ckpts_emitted=0;
  int last_ckpt_cycle=-1;
  int final_cycle=0;
  // events for responses: list of (time, op*) for hit/fwd/vb ready + gather slot free
  struct Resp{int time; SimOp* op;};
  std::vector<Resp> resps;
  const int MAXC=2000000;
  int dispatch_rr=0;
  for(int t=0;t<MAXC;t++){
    final_cycle=t;
    while(t>=ref_due){ if(ref_debt==0) ref_oldest_due=ref_due; ref_debt++; ref_due+=REF_PERIOD; }
    // A: DRAM completions
    for(size_t i=0;i<inflight_bursts.size();){
      DramReq* rq=inflight_bursts[i];
      if(rq->completion<=t){
        rq->done=true;
        if(rq->kind==0){ // fill
          MSHR &m=mshrs[rq->mshr];
          // install cache line: choose victim now
          { int set=m.set; int way=-1; for(int w=0;w<4;w++) if(!cache[set][w].valid){way=w;break;}
            if(way<0){ way=plru_victim(set); }
            m.way=way;
            if(cache[set][way].valid && cache[set][way].line!=m.line){
              if(m.is_prefetch && std::any_of(pf_reserved.begin(),pf_reserved.end(),[&](auto &pr){return pr.first==cache[set][way].line;})) pf_clear_line(cache[set][way].line);
              VBEntry ne; ne.line=cache[set][way].line; ne.dirty=cache[set][way].dirty; ne.data=cache[set][way].data;
              vb.push_back(ne);
              if((int)vb.size()>4){ VBEntry old=vb.front(); vb.pop_front(); if(old.dirty){ DramReq* wrq=make_dram_req(1,old.line<<2,t); wrq->line=old.line; wrq->data=old.data; wb_queue.push_back(wrq); } }
            }
          }
          fill_install_seq++;
          for(size_t pi=0;pi<pf_reserved.size();){ auto &pr=pf_reserved[pi]; if(fill_install_seq-pr.second>=PF_DROP_K){ std::uint32_t ln=pr.first; int s2=ln&31; for(int w=0;w<4;w++) if(cache[s2][w].valid && cache[s2][w].line==ln && !cache[s2][w].dirty) cache[s2][w].valid=false; for(size_t vi=0;vi<vb.size();vi++) if(vb[vi].line==ln && !vb[vi].dirty){ vb.erase(vb.begin()+vi); break; } pf_set_mark[s2]=false; pf_reserved.erase(pf_reserved.begin()+pi); } else pi++; }
          CacheLine &cl=cache[m.set][m.way];
          cl.valid=true; cl.reserved=false; cl.line=m.line; cl.dirty=m.upd_dirty;
          for(int w=0;w<4;w++) cl.data[w]=dram[(m.line<<2)+w];
          cl.owner = m.waiters.empty()?0:m.waiters[0]->stream;
          plru_touch(m.set,m.way);
          if(m.is_prefetch && m.waiters.empty()) pf_reserved.push_back({m.line,fill_install_seq});
          for(SimOp* op: m.waiters){ op->operand_ready=t + (op->mode==1?1:0); if(op->gather_inflight){op->gather_inflight=false; gather_resident--; gres[op->stream]--;} }
          m.active=false; m.waiters.clear(); m.req=nullptr;
        } else if(rq->kind==1){ // wb
          for(int w=0;w<4;w++) dram[(rq->line<<2)+w]=rq->data[w];
          // remove from wb_queue if present (it is popped at admission)
        } else if(rq->kind==2){ // store
          dram[rq->store_addr]=rq->store_data;
          std::uint32_t line=rq->store_addr>>2; int set=line&31; int woff=rq->store_addr&3;
          for(int w=0;w<4;w++) if(cache[set][w].valid && !cache[set][w].reserved && cache[set][w].line==line) cache[set][w].data[woff]=rq->store_data;
          for(auto &e: vb) if(e.line==line) e.data[woff]=rq->store_data;
          auto &sb=st[rq->stream].store_buf;
          for(auto it=sb.begin();it!=sb.end();++it) if(it->req==rq){ sb.erase(it); break; }
        }
        inflight_bursts.erase(inflight_bursts.begin()+i);
      } else i++;
    }
    // A2 responses
    for(size_t i=0;i<resps.size();){
      if(resps[i].time<=t){
        SimOp* op=resps[i].op; op->operand_ready=resps[i].time;
        if(op->gather_inflight){op->gather_inflight=false; gather_resident--; gres[op->stream]--;}
        resps.erase(resps.begin()+i);
      } else i++;
    }
    // B retire
    for(int s=0;s<2;s++){
      auto &S=st[s];
      if(S.rob.empty()) continue;
      SimOp* op=S.rob.front();
      if(op->exec_start<0 || op->exec_end>t) continue;
      bool needs_store = (op->mode!=1) && (op->is_empty || op->is_final);
      if(needs_store && S.store_credit>=4) continue;
      // retire it
      S.rob.pop_front(); op->retired=true; if(S.issued==op) S.issued=nullptr;
      std::uint32_t result=0;
      if(op->is_empty){
        result=0; S.acc=0;
        // store zero below
      } else if(op->val==0){
        if(op->mode==1){ result=0; }
        else if(op->is_final){ result=S.acc; }
        else result=0;
      } else if(op->mode==1){ // UPD
        std::uint32_t nv = arch[op->col] + op->val; arch[op->col]=nv; result=nv;
        // update cache/vb data & dirty
        std::uint32_t line=op->col>>2; int set=line&31; int woff=op->col&3; bool found=false;
        for(int w=0;w<4;w++) if(cache[set][w].valid && cache[set][w].line==line){cache[set][w].data[woff]=nv; cache[set][w].dirty=true; found=true;}
        if(!found){ for(auto &e:vb) if(e.line==line){e.data[woff]=nv; e.dirty=true; found=true;} }
        if(!found){ dram[op->col]=nv; }
      } else { // SPMV / CONST
        std::uint32_t operand = (op->mode==2)? (std::uint32_t)op->imm : arch[op->col];
        std::uint32_t prod = op->val * operand;
        if(op->is_final){ result = S.acc + prod; }
        else { result = prod; S.acc += prod; }
      }
      if(needs_store){
        std::uint32_t store_val = op->is_empty?0: (op->val==0? S.acc : result);
        // for nonzero final, result is acc total; for zero final result=S.acc already, store_val=S.acc
        if(!op->is_empty && op->val!=0) store_val=result;
        arch[op->dst]=store_val;
        StoreEnt se; se.addr=op->dst; se.data=store_val;
        DramReq* rq=make_dram_req(2,op->dst,t); rq->stream=s; rq->prep_since=t-1; rq->store_addr=op->dst; rq->store_data=store_val;
        se.req=rq; S.store_buf.push_back(se); S.store_credit++; store_req_queue[s].push_back(rq);
        S.acc=0;
      } else if(op->is_final && op->mode!=1){
        S.acc=0;
      }
      if(op->is_final) S.acc=0;
      digest_[s]=rotl32(digest_[s],5)^result;
      retired_total++;
    }
    if(retired_total/128>ckpts_emitted){ ckpts_emitted=retired_total/128; Checkpoint cp; cp.delta=(std::uint32_t)(t-last_ckpt_cycle); cp.digest0=digest_[0]; cp.digest1=digest_[1]; pending_checkpoints_.push_back(cp); last_ckpt_cycle=t; }
    if(retired_total>=total_expected && st[0].store_buf.empty() && st[1].store_buf.empty() && wb_queue.empty() && window.empty() && inflight_bursts.empty()){
      final_cycle=t; break;
    }
    // C exec starts
    for(int s=0;s<2;s++){
      auto &S=st[s];
      if(!S.issued && !S.rob.empty()){ S.issued=S.rob.front(); S.rob_occ--; }
      if(S.exec_free>t) continue;
      // next op to execute is first in rob not started (rob is in order; retired popped)
      SimOp* cand=nullptr;
      for(SimOp* op: S.rob){ if(op->exec_start<0){cand=op; break;} }
      if(!cand) continue;
      if(cand->operand_ready>t) continue;
      cand->exec_start=t;
      int dur=0;
      if(cand->is_empty) dur=1;
      else if(cand->val==0) dur=0;
      else if(cand->mode==1) dur=1;
      else { dur=byte_len_abs(cand->val); if(cand->is_final) dur+=1; }
      cand->exec_end=t+dur;
      S.exec_free=t+dur;
      if(dur==0) S.exec_free=t; // can start another next cycle (only one start per cycle here)
    }
    // D gather grant (one per cycle if cache port free)
    if(cache_port_free<=t){
      // find first grantable
      int chosen=-1;
      for(size_t gi=0;gi<gather_wait.size();gi++){
        SimOp* op=gather_wait[gi];
        std::uint32_t line=op->col>>2; int set=line&31;
        // store buffer forward check (both streams, exact addr)
        bool fwd=false;
        for(int ss=0;ss<2;ss++) for(auto &se: st[ss].store_buf) if(se.addr==op->col) fwd=true;
        if(fwd){ chosen=(int)gi; break; }
        // MSHR merge
        int mi=-1; for(int i=0;i<4;i++) if(mshrs[i].active && mshrs[i].line==line) mi=i;
        if(mi>=0){ if((op->mode==1 && !mshrs[mi].waiters.empty()) || !mshr_can_merge(mshrs[mi],op)){ op->replay=true; if(op->gather_inflight){op->gather_inflight=false; gather_resident--; gres[op->stream]--;} continue; } else {chosen=(int)gi; break;} }
        // cache hit
        bool hit=false; for(int w=0;w<4;w++) if(cache[set][w].valid && !cache[set][w].reserved && cache[set][w].line==line) hit=true;
        if(hit){ chosen=(int)gi; break; }
        // vb hit
        bool vbhit=false; for(auto &e:vb) if(e.line==line) vbhit=true;
        if(vbhit){ chosen=(int)gi; break; }
        // miss: need MSHR
        bool has_mshr=false; for(int i=0;i<4;i++) if(!mshrs[i].active) has_mshr=true;
        if(!has_mshr) continue;
        if(!can_allocate(set)) continue;
        chosen=(int)gi; break;
      }
      if(chosen>=0){
        SimOp* op=gather_wait[chosen]; gather_wait.erase(gather_wait.begin()+chosen); if(op->gather_inflight){op->gather_inflight=false; gather_resident--; gres[op->stream]--;}
        std::uint32_t line=op->col>>2; int set=line&31;
        bool fwd=false; for(int ss=0;ss<2;ss++) for(auto &se: st[ss].store_buf) if(se.addr==op->col) fwd=true;
        int port_occ = 1;
        if(op->mode==1) {
          // upd hits occupy extra cycle; will adjust below in hit cases
        }
        if(fwd){
          resps.push_back({t+FWD_LAT,op});
          if(op->mode!=1){ for(size_t _i=0;_i<gather_wait.size();){ SimOp* _p=gather_wait[_i]; if(_p->mode!=1 && _p->stream!=op->stream && _p->col==op->col){ gather_wait.erase(gather_wait.begin()+_i); if(_p->gather_inflight){_p->gather_inflight=false; gather_resident--; gres[_p->stream]--;} resps.push_back({t+FWD_LAT,_p}); } else _i++; } }
          if(op->mode==1) port_occ=2;
        } else {
          int mi=-1; for(int i=0;i<4;i++) if(mshrs[i].active && mshrs[i].line==line) mi=i;
          if(mi>=0){
            if(mshrs[mi].is_prefetch) pf_clear_line(line);
            port_occ=1; bool _paired=mshr_paired(mshrs[mi],op); mshrs[mi].waiters.push_back(op); op->mshr=mi; if(op->mode==1) mshrs[mi].upd_dirty=true; if(!_paired){ op->gather_inflight=true; gather_resident++; gres[op->stream]++; } 
            if(op->mode!=1){ for(size_t _i=0;_i<gather_wait.size();){ SimOp* _p=gather_wait[_i]; if(_p->mode!=1 && _p->stream!=op->stream && (_p->col>>2)==line && mshr_can_merge(mshrs[mi],_p)){ gather_wait.erase(gather_wait.begin()+_i); if(_p->gather_inflight && mshr_paired(mshrs[mi],_p)){ _p->gather_inflight=false; gather_resident--; gres[_p->stream]--; } mshrs[mi].waiters.push_back(_p); _p->mshr=mi; } else _i++; } }
          } else {
            int hitway=-1; for(int w=0;w<4;w++) if(cache[set][w].valid && !cache[set][w].reserved && cache[set][w].line==line) hitway=w;
            if(hitway>=0){
              pf_clear_line(line);
              plru_touch(set,hitway); if(op->mode==1){cache[set][hitway].dirty=true; port_occ=2;}
              if(op->replay){ port_occ=std::max(port_occ,2); resps.push_back({t+HIT_LAT+2,op}); } else resps.push_back({t+HIT_LAT,op});
              if(op->mode!=1 && !op->replay){ for(size_t _i=0;_i<gather_wait.size();){ SimOp* _p=gather_wait[_i]; if(_p->mode!=1 && _p->stream!=op->stream && !_p->replay && (_p->col>>2)==line){ gather_wait.erase(gather_wait.begin()+_i); if(_p->gather_inflight){_p->gather_inflight=false; gather_resident--; gres[_p->stream]--;} resps.push_back({t+HIT_LAT,_p}); } else _i++; } }
            } else {
              int vbi=-1; for(size_t i=0;i<vb.size();i++) if(vb[i].line==line) vbi=(int)i;
              if(vbi>=0){
                pf_train(op,line,t);
                VBEntry ve=vb[vbi]; vb.erase(vb.begin()+vbi);
                // choose way: invalid lowest, else plru victim not reserved
                int way=-1; for(int w=0;w<4;w++) if(!cache[set][w].valid && !cache[set][w].reserved){way=w;break;}
                if(way<0){ way=plru_victim(set); if(cache[set][way].reserved){ /* fallback first non-reserved */ for(int w=0;w<4;w++) if(!cache[set][w].reserved) way=w; }
                  // evicted way goes to vb (newest)
                  if(cache[set][way].valid){ VBEntry ne; ne.line=cache[set][way].line; ne.dirty=cache[set][way].dirty; ne.data=cache[set][way].data; vb.push_back(ne); }
                }
                cache[set][way].valid=true; cache[set][way].line=ve.line; cache[set][way].dirty=ve.dirty || (op->mode==1); cache[set][way].data=ve.data; cache[set][way].reserved=false; cache[set][way].owner=op->stream;
                plru_touch(set,way); if(op->mode==1) port_occ=2;
                resps.push_back({t+VB_LAT,op});
                if(op->mode!=1){ for(size_t _i=0;_i<gather_wait.size();){ SimOp* _p=gather_wait[_i]; if(_p->mode!=1 && _p->stream!=op->stream && !_p->replay && (_p->col>>2)==line){ gather_wait.erase(gather_wait.begin()+_i); if(_p->gather_inflight){_p->gather_inflight=false; gather_resident--; gres[_p->stream]--;} resps.push_back({t+VB_LAT,_p}); } else _i++; } }
              } else {
                // miss allocate
                port_occ=2;
                int mi2=-1; for(int i=0;i<4;i++) if(!mshrs[i].active){mi2=i;break;}
                MSHR &m=mshrs[mi2]; m.active=true; m.is_prefetch=false; m.line=line; m.set=set; m.way=-1; m.waiters.clear(); m.waiters.push_back(op); op->mshr=mi2; m.upd_dirty=(op->mode==1); op->gather_inflight=true; gather_resident++; gres[op->stream]++; 
                DramReq* rq=make_dram_req(0,line<<2,t); rq->mshr=mi2; rq->prep_since=op->dispatch_cycle+1; m.req=rq; fill_queue.push_back(rq);
                pf_train(op,line,t);
                if(op->mode!=1){ for(size_t _i=0;_i<gather_wait.size();){ SimOp* _p=gather_wait[_i]; if(_p->mode!=1 && _p->stream!=op->stream && (_p->col>>2)==line && mshr_can_merge(m,_p)){ gather_wait.erase(gather_wait.begin()+_i); if(_p->gather_inflight && mshr_paired(m,_p)){ _p->gather_inflight=false; gather_resident--; gres[_p->stream]--; } m.waiters.push_back(_p); _p->mshr=mi2; } else _i++; } }
              }
            }
          }
        }
        cache_port_free=t+port_occ;
      }
    }

    // D2 prefetch issue from pending queue (demand grants above have priority)
    while(!pending_pf.empty()){
      PendPF pf=pending_pf.front();
      if(pf.earliest>t) break;
      std::uint32_t line=pf.line; int set=line&31;
      bool exists=false;
      for(int w=0;w<4;w++) if(cache[set][w].valid && !cache[set][w].reserved && cache[set][w].line==line) exists=true;
      for(auto &e:vb) if(e.line==line) exists=true;
      for(int i=0;i<4;i++) if(mshrs[i].active && mshrs[i].line==line) exists=true;
      if(exists){ pf_set_mark[set]=false; pending_pf.pop_front(); continue; }
      int mi2=-1; for(int i=0;i<4;i++) if(!mshrs[i].active){mi2=i;break;}
      if(mi2<0) break;
      pending_pf.pop_front();
      MSHR &m=mshrs[mi2]; m.active=true; m.line=line; m.set=set; m.way=-1; m.waiters.clear(); m.upd_dirty=false; m.is_prefetch=true; m.pf_stream=pf.stream;
      DramReq* rq=make_dram_req(0,line<<2,t); rq->mshr=mi2; m.req=rq; fill_queue.push_back(rq);
      // issue at most one prefetch per cycle
      break;
    }
    // E dispatch (one per stream, round robin order for gather capacity contention)
    for(int k=0;k<2;k++){
      int s=(dispatch_rr+k)%2;
      auto &S=st[s];
      if(S.fifo.empty()) continue;
      if(S.rob_occ>=8) continue;
      SimOp* op=S.fifo.front();
      if(op->needs_gather()){
        int _oth=1-s; bool _oact = (st[_oth].fetch_op_idx < all_ops[_oth].size()) || !st[_oth].fifo.empty() || !st[_oth].rob.empty();
        if(gather_resident>=8) continue;
        if(_oact && gres[s]>=6) continue;
      }
      S.fifo.pop_front(); S.rob.push_back(op); S.rob_occ++; op->dispatch_cycle=t;
      if(op->needs_gather()){ op->gather_waiting=true; op->gather_inflight=true; gather_resident++; gres[op->stream]++; gather_wait.push_back(op); }
      else { op->operand_ready=t+BYPASS_LAT; }
    }
    dispatch_rr^=1;
    // F fetch
    for(int s=0;s<2;s++){
      auto &S=st[s];
      if(S.fetch_op_idx>=all_ops[s].size()) continue;
      if((int)S.fifo.size()>=8) continue;
      SimOp* nextop=all_ops[s][S.fetch_op_idx];
      if(S.need_header){
        // header cycle
        S.cur_row=nextop->row_id;
        if(nextop->is_empty){
          // empty op generated in header cycle
          S.fifo.push_back(nextop); S.fetch_op_idx++; S.need_header=true;
        } else {
          S.need_header=false;
        }
      } else {
        S.fifo.push_back(nextop); S.fetch_op_idx++;
        if(nextop->is_final) S.need_header=true;
      }
    }
    // G DRAM: admit to window (oldest head among queues)
    while((int)window.size()<8){
      DramReq* best=nullptr; int which=-1; int which_s=0;
      auto consider=[&](DramReq* rq,int w,int ws){ if(rq && (!best || rq->seq<best->seq)){best=rq; which=w; which_s=ws;} };
      if(!fill_queue.empty()) consider(fill_queue.front(),0,0);
      if(!wb_queue.empty()) consider(wb_queue.front(),1,0);
      for(int s=0;s<2;s++) if(!store_req_queue[s].empty()) consider(store_req_queue[s].front(),2,s);
      if(!best) break;
      if(which==0) fill_queue.pop_front(); else if(which==1) wb_queue.pop_front(); else { store_req_queue[which_s].pop_front(); }
      window.push_back(best);
    }
    // DRAM burst selection
    if(bus_free<=t && !ref_closing && ref_timer==0){
      DramReq* best=nullptr;
      for(DramReq* rq: window){
        if(rq->arrival+SCHED_LEAD>t) continue;
        if(bank_open[rq->bank]!=rq->row || bank_ready[rq->bank]>t) continue;
        bool blocked=false; for(DramReq* o: window) if(o->bank==rq->bank && o->seq<rq->seq && o->row!=rq->row && (t-o->arrival>=DRAM_AGE)) blocked=true;
        if(blocked) continue;
        { int _dir = (rq->kind==0?0:1); if(last_burst_dir>=0 && _dir!=last_burst_dir && t<bus_free+3) continue; }
        if(!best || rq->seq<best->seq) best=rq;
      }
      if(best){
        best->started=true; last_burst_dir=(best->kind==0?0:1); best->completion=t+CAS_LAT+best->burst+(best->kind==0?FILL_RETURN:0); bus_free=t+best->burst; bank_pre_earliest[best->bank]=(best->kind==0? std::max(bank_act[best->bank]+11, t+8) : (best->kind==1? t+CAS_LAT+14 : t+CAS_LAT+best->burst)); bank_pre_slow[best->bank]=(best->kind==0? bank_act[best->bank]+14 : bank_pre_earliest[best->bank]);

        bank_last[best->bank]=t+CAS_LAT+best->burst;
        if(best->kind==2 && st[best->stream].store_credit>0) st[best->stream].store_credit--; window.erase(std::remove(window.begin(),window.end(),best),window.end());
        inflight_bursts.push_back(best);
      }
    }
    // Refresh sequencing
    if(ref_timer>0){ ref_timer--; }
    else if(ref_closing){
      bool all_closed=true; for(int b=0;b<4;b++) if(bank_open[b]!=-1) all_closed=false;
      if(all_closed){ bool ready=true; for(int b=0;b<4;b++) if(bank_ready[b]>t) ready=false; if(ready){ ref_timer=REF_RFC; ref_closing=false; if(ref_debt>0) ref_debt--; } }
      else { for(int b=0;b<4;b++){ if(bank_open[b]!=-1 && bank_pre_earliest[b]<=t && bank_ready[b]<=t){ bank_open[b]=-1; bank_ready[b]=t+T_RP; bank_last[b]=t; break; } } }
    } else if(ref_debt>0){
      ref_closing=true;
    }
    // DRAM prep command (one per cycle)
    if(!ref_closing && ref_timer==0){
      DramReq* best=nullptr;
      for(DramReq* rq: window){
        if(bank_ready[rq->bank]>t) continue;
        if(bank_open[rq->bank]!=-1 && bank_pre_earliest[rq->bank]>t) continue;
        if(bank_open[rq->bank]!=-1 && bank_pre_slow[rq->bank]>t && bank_pre_slow[rq->bank]>bank_pre_earliest[rq->bank]){ int qc=0; for(DramReq* o: window) if(o->bank==rq->bank) qc++; if(qc>PRE_QTHRESH) continue; }
        if(bank_open[rq->bank]==rq->row) continue;
        bool head=true; for(DramReq* o: window) if(o->bank==rq->bank && o->seq<rq->seq) head=false;
        if(!head) continue;
        if(!best || rq->seq<best->seq) best=rq;
      }
      if(best){
        int b=best->bank; int ps=best->prep_since;
        if(bank_open[b]!=-1){
          int pe=t; if(ps>=0 && bank_last[b]<=ps) pe=std::min(t,std::max(ps,bank_pre_earliest[b]));
          bank_open[b]=-1; bank_ready[b]=pe+T_RP;
          if(pe<t && bank_ready[b]<=t){ int ae=std::min(t,std::max(ps,bank_ready[b])); bank_open[b]=best->row; bank_act[b]=ae; bank_ready[b]=ae+T_RCD; }
        }
        else {
          int ae=t; if(ps>=0 && bank_last[b]<=ps) ae=std::min(t,std::max(ps,bank_ready[b]));
          bank_open[b]=best->row; bank_ready[b]=ae+T_RCD; bank_act[b]=ae;
        }
        bank_last[b]=t;
      } else {
        // idle close
        for(int b=0;b<4;b++){
          if(bank_open[b]!=-1 && bank_ready[b]<=t && bank_pre_earliest[b]<=t && t-bank_last[b]>=IDLE_CLOSE){
            bool pending=false; for(DramReq* rq:window) if(rq->bank==b) pending=true; for(DramReq* rq:fill_queue) if(rq->bank==b) pending=true; for(DramReq* rq:wb_queue) if(rq->bank==b) pending=true; for(int s=0;s<2;s++) for(DramReq* rq:store_req_queue[s]) if(rq->bank==b) pending=true;
            if(!pending){ bank_open[b]=-1; bank_ready[b]=t+T_RP; bank_last[b]=t; break; }
          }
        }
      }
    }
  }
  total_ops_=retired_total;
  cycles=(std::uint32_t)std::max(0,final_cycle+1);
  last_cycles_=cycles;
  // write back architectural memory to device storage
  for(int i=0;i<131072;i++) store_le32(data_.data()+4*i, arch[i]);
  status_ &= ~1U; status_ |= 2U;
  if(retired_total<total_expected) status_|=4U;
}

bool DeviceVP::read_word(std::uint64_t address, std::uint32_t& value) {
  if (address + 4U <= kDataEnd) {
    value = load_le32(data_.data() + address);
    return true;
  }
  if (address >= kCsr0Base && address + 4U <= kCsr0Base + csr0_.size()) {
    value = load_le32(csr0_.data() + (address - kCsr0Base));
    return true;
  }
  if (address >= kCsr1Base && address + 4U <= kCsr1Base + csr1_.size()) {
    value = load_le32(csr1_.data() + (address - kCsr1Base));
    return true;
  }
  if (address < kMmioBase || address + 4U > kMmioEnd) return false;
  switch (address - kMmioBase) {
    case 0x04:
      value = (status_ & 7U) |
              ((std::uint32_t(pending_checkpoints_.size()) & 0xffffU) << 8);
      return true;
    case 0x08: case 0x0c: case 0x10:
    case 0x14: case 0x18: case 0x1c:
      value = stream_regs_[(address - kMmioBase - 8U) / 4U];
      return true;
    case 0x20: value = digest_[0]; return true;
    case 0x24: value = digest_[1]; return true;
    case 0x28: value = total_ops_; return true;
    case 0x30:
      if (pending_checkpoints_.empty()) value = 0;
      else {
        checkpoint_shadow_ = pending_checkpoints_.front();
        pending_checkpoints_.pop_front();
        value = 1;
      }
      return true;
    case 0x34: value = checkpoint_shadow_.delta; return true;
    case 0x38: value = checkpoint_shadow_.digest0; return true;
    case 0x3c: value = checkpoint_shadow_.digest1; return true;
    default: return false;
  }
}

bool DeviceVP::write_word(std::uint64_t address, std::uint32_t value) {
  if ((status_ & 1U) != 0U && !(address == kMmioBase && (value & 2U)))
    return false;
  if (address + 4U <= kDataEnd) {
    store_le32(data_.data() + address, value);
    return true;
  }
  if (address >= kCsr0Base && address + 4U <= kCsr0Base + csr0_.size()) {
    store_le32(csr0_.data() + (address - kCsr0Base), value);
    return true;
  }
  if (address >= kCsr1Base && address + 4U <= kCsr1Base + csr1_.size()) {
    store_le32(csr1_.data() + (address - kCsr1Base), value);
    return true;
  }
  if (address < kMmioBase || address + 4U > kMmioEnd) return false;
  switch (address - kMmioBase) {
    case 0x00: {
      if (value & 2U) reset_execution(false);
      if (value & 1U) {
        status_ = 1U;
        std::uint32_t cycles = 0;
        execute_start(cycles);
      }
      return true;
    }
    case 0x08: case 0x0c: case 0x10:
    case 0x14: case 0x18: case 0x1c:
      stream_regs_[(address - kMmioBase - 8U) / 4U] = value;
      return true;
    default: return false;
  }
}

void DeviceVP::b_transport(tlm::tlm_generic_payload& trans,
                           sc_core::sc_time& delay) {
  const auto address = trans.get_address();
  auto* bytes = trans.get_data_ptr();
  if (!bytes || trans.get_data_length() != 4U || (address & 3U) != 0U ||
      trans.get_streaming_width() != 4U || trans.get_byte_enable_ptr() != nullptr) {
    trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    return;
  }
  bool ok = false;
  if (trans.is_read()) {
    std::uint32_t out = 0;
    ok = read_word(address, out);
    if (ok) store_le32(bytes, out);
  } else if (trans.is_write()) {
    const std::uint32_t in = load_le32(bytes);
    ok = write_word(address, in);
  }
  bool busy_write = false;
  if (trans.is_write() && (status_ & 1U)) {
    const bool memory = address < kDataEnd ||
        (address >= kCsr0Base && address + 4U <= kCsr0Base + csr0_.size()) ||
        (address >= kCsr1Base && address + 4U <= kCsr1Base + csr1_.size());
    const auto off = address - kMmioBase;
    const bool mapped = address >= kMmioBase && address + 4U <= kMmioEnd &&
        (off == 0x00 || (off >= 0x08 && off <= 0x1c && (off & 3U) == 0));
    busy_write = memory || mapped;
  }
  trans.set_response_status(ok ? tlm::TLM_OK_RESPONSE :
      (busy_write ? tlm::TLM_COMMAND_ERROR_RESPONSE :
       tlm::TLM_ADDRESS_ERROR_RESPONSE));
  if (ok && trans.is_write() && address == kMmioBase && (load_le32(bytes) & 1U))
    delay += sc_core::sc_time(10.0 * double(last_cycles_), sc_core::SC_NS);
}
