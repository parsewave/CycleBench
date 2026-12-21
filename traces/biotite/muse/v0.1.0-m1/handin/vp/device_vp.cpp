#include "device_vp.h"
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <array>
#include <deque>
#include <memory>
#include <utility>
#include <vector>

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

// Timing constants recovered from device observations.
constexpr int HIT_LAT = 3;
constexpr int VB_LAT = 4;
constexpr int FWD_LAT = 1;
constexpr int FILL_VISIBLE = 11;
constexpr int FILL_MISS_PREP = 7;
constexpr int ACT_LAT = 5;
constexpr int ACT_LAT_F = 5;
constexpr int MISS_PREP_LAT = 9;
constexpr int ACT_SPACING = 4;
constexpr int INSTALL_LAT = 6;
constexpr int WAITER_CAP = 4;
constexpr int AGE_THRESH = 12;
constexpr int STARVE_THRESH = 8;
constexpr int PF_CONF = 1;
constexpr int PF_MAXSTRIDE = 31;
constexpr int PF_DEBTMAX = 7;
constexpr int BUS_TURN = 2;
constexpr int BUS_TURN_WR = 0;
constexpr int IDLE_CLOSE = 28;
constexpr int WB_BUS_EXTRA = 8;
constexpr int REF_FIRST = 2048;
constexpr int REF_PERIOD = 1024;
constexpr int REF_DUR = 16;

std::uint32_t rotl5(std::uint32_t x) { return (x << 5) | (x >> 27); }
int mult_cycles(std::uint32_t v) {
  std::int32_t sv = std::int32_t(v);
  std::int64_t a = sv < 0 ? -std::int64_t(sv) : sv;
  if (a < 256) return 1;
  if (a < 65536) return 2;
  if (a < 16777216) return 3;
  return 4;
}

template <typename T>
void erase_ptr(std::vector<T*>& v, T* p) {
  auto it = std::find(v.begin(), v.end(), p);
  if (it != v.end()) v.erase(it);
}
template <typename T>
bool contains_ptr(const std::vector<T*>& v, T* p) {
  return std::find(v.begin(), v.end(), p) != v.end();
}

struct Store;
struct EntryDef { int operand = 0; std::uint32_t val = 0; int tag = 0; };
struct RowDef { int mode = 0; std::uint32_t dst = 0; std::vector<EntryDef> entries; };

struct Op {
  int stream = 0, seq = 0, mode = 0;
  std::uint32_t dst = 0;
  int operand = 0;
  std::uint32_t val = 0;
  int tag = 0;
  bool is_final = false, is_empty = false;
  int dispatch_done = -1;
  bool has_resident = false; int resident_since = -1;
  int arrival = 0;
  bool has_op_ready = false; int operand_ready = -1;
  bool has_op_value = false; std::uint32_t operand_value = 0;
  bool has_exec_done = false; int exec_done = -1;
  bool has_result = false; std::uint32_t result = 0;
  bool granted = false, exec_started = false;
  Store* fwd_store = nullptr;
  bool need_gather() const { return !is_empty && mode != 2 && val != 0; }
  int line() const { return (operand & 0x1ffff) >> 2; }
  int word() const { return operand & 3; }
};

struct Fetch {
  int stream = 0;
  const std::vector<RowDef>* rows = nullptr;
  int row_idx = 0, entry_idx = 0, state = 2, seq = 0;  // 0 header 1 entries 2 done
  bool has_pending = false; int pend_time = 0, pend_kind = 0; Op* pend_op = nullptr;
};

struct CacheLine {
  bool valid = false; int tag = -1; std::array<std::uint32_t, 4> data{};
  bool dirty = false; int owner = 0; bool pending = false; bool pref = false;
};
struct VBEntry { int line = 0; std::array<std::uint32_t, 4> data{}; bool dirty = false; };
struct DramReq;
struct Store;
struct MSHR {
  int line = 0, set = 0, way = 0;
  std::vector<Op*> waiters;
  DramReq* req = nullptr;
  bool has_done_time = false; int done_time = -1;
  bool has_return = false; std::array<std::uint32_t, 4> return_data{};
  bool bypassed = false;
  std::array<std::uint32_t, 4> final_data{};
  bool dirty_flag = false, is_pref = false, pf_counted = false;
};
enum ReqKind { RK_FILL = 0, RK_WB = 1, RK_STORE = 2 };
struct DramReq {
  int kind = 0; int addr = 0; int line = 0; int seq = 0; int visible = 0;
  MSHR* mshr = nullptr; Store* store = nullptr;
  std::array<std::uint32_t, 4> data{};
  int burst_len = 8;
  int prep_start = -1, prep_done = -1, burst_start = -1, done = -1;
  bool completed = false; int admitted = -1; int ready_lat = 0; int bnb = 0;
  int bank = 0, row = 0;
};
struct Store {
  int stream = 0; int addr = 0; std::uint32_t value = 0; int enqueue = 0;
  DramReq* req = nullptr; bool done = false;
};
struct PfEntry { bool valid = false; int tag = -1, last = 0, stride = 0, conf = 0; };

struct Ckpt { std::uint32_t delta, d0, d1; };

class Sim {
 public:
  Sim(std::vector<std::uint32_t> data, std::array<std::vector<RowDef>, 2> rows)
      : dram(std::move(data)), rows_(std::move(rows)) {
    op_pool.reserve(8192);
    for (int st = 0; st < 2; ++st) {
      fetch[st].stream = st;
      fetch[st].rows = &rows_[st];
      fetch[st].state = rows_[st].empty() ? 2 : 0;
    }
    for (int sset = 0; sset < 32; ++sset) lru[sset] = {0, 1, 2, 3};
    for (int b = 0; b < 4; ++b) { bank_open[b] = -1; bank_last[b] = -100000; bank_write_done[b] = -100000; }
    total_ops = 0;
    for (auto& rs : rows_) for (auto& r : rs) total_ops += r.entries.empty() ? 1 : int(r.entries.size());
  }

  std::vector<std::uint32_t> dram;
  std::array<std::vector<RowDef>, 2> rows_;
  std::vector<Op> op_pool;
  Fetch fetch[2];
  std::deque<Op*> fifo[2];
  std::deque<Op*> rob[2];
  int mult_busy[2] = {0, 0};
  std::uint32_t acc[2] = {0, 0}, digest[2] = {0, 0};
  int retired[2] = {0, 0};
  int total_retired = 0, next_ckpt = 128, last_ckpt_time = 0;
  std::vector<Ckpt> ckpts;
  int arrival_counter = 0, admit_rr = 0, dispatch_order = 0;
  int grant_busy_until = 0, recent_line = -1;
  int starve[2] = {0, 0};
  bool granted_streams[2] = {false, false};
  PfEntry pf_table[8];
  int pf_debt = 0;
  bool pf_marks[32] = {};
  std::vector<std::pair<int, int>> pf_resv;
  CacheLine cache[32][4];
  std::vector<int> lru[32];
  std::vector<VBEntry> vb;
  std::vector<MSHR*> mshrs;
  std::vector<std::unique_ptr<MSHR>> mshr_pool;
  std::vector<Store*> store_buf[2];
  std::vector<DramReq*> wbb;
  std::vector<DramReq*> fill_queue;
  std::vector<DramReq*> window;
  std::vector<Store*> pending_stores;
  std::vector<std::unique_ptr<Store>> store_pool;
  std::vector<std::unique_ptr<DramReq>> req_pool;
  std::vector<DramReq*> dram_reqs;
  int dram_seq = 0;
  int bank_open[4], bank_free[4] = {0, 0, 0, 0}, bank_last[4], bank_write_done[4];
  DramReq* bank_reserved[4] = {nullptr, nullptr, nullptr, nullptr};
  bool bank_last_write[4] = {false, false, false, false};
  int bus_busy_until = 0;
  bool has_last_dir = false, last_burst_dir = false;
  int last_burst_done = 0;
  int next_act_time = 0, next_refresh = REF_FIRST, refresh_until = 0;
  int total_ops = 0, time = 0;

  // cache utils
  int cache_lookup_way(int line, int& set_out) {
    set_out = line & 31;
    int tag = line >> 5;
    for (int w = 0; w < 4; ++w) {
      CacheLine& cl = cache[set_out][w];
      if (cl.valid && cl.tag == tag) return w;
    }
    return -1;
  }
  void touch(int set, int w) {
    auto& v = lru[set];
    auto it = std::find(v.begin(), v.end(), w);
    if (it != v.end()) { v.erase(it); v.push_back(w); }
  }
  int choose_victim(int set) {
    for (int w : lru[set]) if (!cache[set][w].valid && !cache[set][w].pending) return w;
    for (int w : lru[set]) if (!cache[set][w].pending) return w;
    return -1;
  }
  int vb_lookup(int line) {
    for (int i = 0; i < int(vb.size()); ++i) if (vb[i].line == line) return i;
    return -1;
  }
  int wb_inflight() {
    int n = 0;
    for (auto& r : req_pool) if (r->kind == RK_WB && !r->completed) ++n;
    return n;
  }
  DramReq* new_req(int kind, int addr, int visible) {
    auto r = std::make_unique<DramReq>();
    r->kind = kind; r->addr = addr; r->line = addr >> 2; r->visible = visible;
    r->burst_len = (kind == RK_STORE) ? 2 : 8;
    r->bank = (addr >> 15) & 3; r->row = (addr >> 8) & 0x7f;
    r->seq = dram_seq++;
    DramReq* p = r.get();
    req_pool.push_back(std::move(r));
    dram_reqs.push_back(p);
    return p;
  }
  DramReq* make_fill_req(MSHR* m, int t) {
    DramReq* r = new_req(RK_FILL, m->line * 4, t);
    r->bnb = t + FILL_VISIBLE;
    r->mshr = m; m->req = r;
    fill_queue.push_back(r);
    return r;
  }
  DramReq* make_store_req(Store* s, int t) {
    DramReq* r = new_req(RK_STORE, s->addr, t);
    r->store = s; s->req = r;
    return r;
  }
  DramReq* make_wb_req(int line, const std::array<std::uint32_t, 4>& data, int t) {
    DramReq* r = new_req(RK_WB, line * 4, t);
    r->data = data;
    wbb.push_back(r);
    return r;
  }
  MSHR* new_mshr(int line, int set, int way) {
    auto m = std::make_unique<MSHR>();
    m->line = line; m->set = set; m->way = way;
    MSHR* p = m.get();
    mshr_pool.push_back(std::move(m));
    return p;
  }
  MSHR* find_mshr(int line) {
    for (MSHR* m : mshrs) if (m->line == line) return m;
    return nullptr;
  }

  Op* make_op(Fetch& f, const RowDef& row, int ei) {
    op_pool.emplace_back();
    Op* o = &op_pool.back();
    o->stream = f.stream; o->seq = f.seq; o->mode = row.mode; o->dst = row.dst;
    if (row.entries.empty()) {
      o->is_empty = true; o->is_final = true;
    } else {
      const EntryDef& e = row.entries[ei];
      o->operand = e.operand; o->val = e.val; o->tag = e.tag;
      o->is_final = (ei == int(row.entries.size()) - 1);
    }
    f.seq += 1;
    return o;
  }

  void run() {
    if (total_ops == 0) { time = 0; return; }
    int t = 0;
    while (t < 2000000) {
      time = t;
      apply_dram_completions(t);
      apply_fill_returns(t);
      apply_fetch_completions(t);
      gather_phase(t);
      dram_phase(t);
      exec_phase(t);
      int retired_ops = retire_phase(t);
      if (retired_ops) {
        if (total_retired >= next_ckpt) {
          int ts = t + 1;
          ckpts.push_back({std::uint32_t(ts - last_ckpt_time), digest[0], digest[1]});
          last_ckpt_time = ts; next_ckpt += 128;
        }
        if (total_retired >= total_ops) break;
      }
      dispatch_phase(t);
      fetch_phase(t);
      ++t;
    }
    time = t;
  }

  void apply_fetch_completions(int t) {
    for (int st = 0; st < 2; ++st) {
      Fetch& f = fetch[st];
      if (f.has_pending && f.pend_time <= t) {
        int kind = f.pend_kind; Op* op = f.pend_op; f.has_pending = false; f.pend_op = nullptr;
        if (kind == 0) {
          const RowDef& row = (*f.rows)[f.row_idx];
          if (row.entries.empty()) {
            fifo[st].push_back(op);
            f.row_idx += 1; f.entry_idx = 0;
            f.state = (f.row_idx < int(f.rows->size())) ? 0 : 2;
          } else { f.state = 1; f.entry_idx = 0; }
        } else {
          fifo[st].push_back(op);
          const RowDef& row = (*f.rows)[f.row_idx];
          f.entry_idx += 1;
          if (f.entry_idx >= int(row.entries.size())) {
            f.row_idx += 1; f.entry_idx = 0;
            f.state = (f.row_idx < int(f.rows->size())) ? 0 : 2;
          }
        }
      }
    }
  }
  void fetch_phase(int t) {
    for (int st = 0; st < 2; ++st) {
      Fetch& f = fetch[st];
      if (f.has_pending || f.state == 2) continue;
      if (f.state == 0) {
        const RowDef& row = (*f.rows)[f.row_idx];
        if (row.entries.empty() && int(fifo[st].size()) >= 8) continue;
        Op* op = row.entries.empty() ? make_op(f, row, 0) : nullptr;
        f.has_pending = true; f.pend_time = t + 1; f.pend_kind = 0; f.pend_op = op;
      } else {
        if (int(fifo[st].size()) >= 8) continue;
        const RowDef& row = (*f.rows)[f.row_idx];
        Op* op = make_op(f, row, f.entry_idx);
        f.has_pending = true; f.pend_time = t + 1; f.pend_kind = 1; f.pend_op = op;
      }
    }
  }
  void dispatch_phase(int t) {
    std::vector<int> offers;
    for (int st = 0; st < 2; ++st) if (!fifo[st].empty() && int(rob[st].size()) < 8) offers.push_back(st);
    int resident = 0;
    for (int ss = 0; ss < 2; ++ss) for (Op* o : rob[ss]) if (o->need_gather() && !o->granted) ++resident;
    int free_slots = 8 - resident;
    std::vector<int> gather_offers;
    for (int st : offers) if (fifo[st].front()->need_gather()) gather_offers.push_back(st);
    bool admitted[2] = {false, false};
    if (int(gather_offers.size()) <= free_slots) {
      for (int st : gather_offers) admitted[st] = true;
    } else if (free_slots == 1 && gather_offers.size() == 2) {
      int chosen = (admit_rr == gather_offers[0] || admit_rr == gather_offers[1]) ? admit_rr : gather_offers[0];
      admitted[chosen] = true; admit_rr = 1 - chosen;
    } else if (free_slots > 0) {
      for (int i = 0; i < free_slots && i < int(gather_offers.size()); ++i) admitted[gather_offers[i]] = true;
    }
    std::vector<int> ordered = offers;
    std::stable_sort(ordered.begin(), ordered.end(), [&](int a, int b) { return (a == dispatch_order ? 0 : 1) < (b == dispatch_order ? 0 : 1); });
    int dispatched = 0;
    for (int st : ordered) {
      Op* op = fifo[st].front();
      if (op->need_gather() && !admitted[st]) continue;
      ++dispatched;
      fifo[st].pop_front();
      op->dispatch_done = t + 1; op->arrival = arrival_counter++;
      rob[st].push_back(op);
      if (op->need_gather()) {
        op->has_resident = true; op->resident_since = t + 1;
        pf_train(op, t);
      } else {
        op->has_op_ready = true; op->operand_ready = t + 1;
        if (op->mode == 2) {
          int imm = op->operand & 0x1ffff;
          if (imm & 0x10000) imm -= 0x20000;
          op->has_op_value = true; op->operand_value = std::uint32_t(imm);
        } else { op->has_op_value = true; op->operand_value = 0; }
      }
    }
    if (dispatched == 2) dispatch_order = 1 - dispatch_order;
  }

  void pf_useful(int line) {
    if (pf_debt > 0) pf_debt -= 1;
    pf_marks[line & 31] = false;
  }
  void pf_train(Op* op, int t) {
    int _lset; bool pf_suppress = (cache_lookup_way(op->line(), _lset) >= 0) || (vb_lookup(op->line()) >= 0);
    int addr = op->operand & 0x1ffff;
    PfEntry& e = pf_table[op->tag & 7];
    if (!e.valid || e.tag != op->tag) {
      e.valid = true; e.tag = op->tag; e.last = addr; e.stride = 0; e.conf = 0; return;
    }
    int stride = addr - e.last; e.last = addr;
    if (stride == e.stride && stride != 0) e.conf += 1;
    else { e.stride = stride; e.conf = 0; }
    if (e.conf < PF_CONF || stride == 0 || (std::abs(stride) > PF_MAXSTRIDE && stride != -32)) return;
    if (pf_suppress) return;
    if (pf_debt >= PF_DEBTMAX) return;
    int pred = addr + stride;
    if (pred < 0 || pred >= 0x20000) return;
    int pline = pred >> 2;
    if (!pf_issue(pline, op->stream, t)) {
      bool present = false;
      for (auto& r : pf_resv) if (r.first == pline) present = true;
      if (!present && pf_resv.size() < 4) pf_resv.push_back({pline, op->stream});
    }
  }
  bool pf_issue(int pline, int stream, int t) {
    if (pf_debt >= PF_DEBTMAX) return false;
    if (find_mshr(pline) != nullptr) return false;
    int set; int w = cache_lookup_way(pline, set);
    if (w >= 0) return false;
    if (vb_lookup(pline) >= 0) return false;
    if (mshrs.size() >= 4) return false;
    int vw = choose_victim(set);
    if (vw < 0) return false;
    CacheLine& victim = cache[set][vw];
    if (victim.valid) {
      if (vb.size() >= 4) {
        VBEntry old = vb[0];
        if (old.dirty && wb_inflight() >= 4) return false;
        vb.erase(vb.begin());
        if (old.dirty) make_wb_req(old.line, old.data, t);
      }
      vb.push_back(VBEntry{(victim.tag << 5) | set, victim.data, victim.dirty});
    }
    victim.valid = false; victim.pending = true; victim.tag = pline >> 5;
    victim.dirty = false; victim.data = {}; victim.owner = stream; victim.pref = false;
    touch(set, vw);
    MSHR* m = new_mshr(pline, set, vw); m->is_pref = true; mshrs.push_back(m);
    make_fill_req(m, t);
    pf_debt += 1; pf_marks[pline & 31] = true;
    return true;
  }
  void pf_service_resv(int t) {
    std::vector<std::pair<int, int>> kept;
    for (auto& pr : pf_resv) {
      int pline = pr.first, stream = pr.second;
      if (find_mshr(pline) != nullptr) continue;
      int set; if (cache_lookup_way(pline, set) >= 0) continue;
      if (!pf_issue(pline, stream, t)) kept.push_back(pr);
    }
    pf_resv = kept;
  }

  bool find_forward(Op* op, std::uint32_t& out) {
    for (int i = int(pending_stores.size()) - 1; i >= 0; --i) {
      Store* s = pending_stores[i];
      if (s->stream != op->stream) continue;
      if (!s->done && s->addr == (op->operand & 0x1ffff)) { out = s->value; return true; }
    }
    return false;
  }

  void gather_phase(int t) {
    pf_service_resv(t);
    std::vector<Op*> cand;
    for (int st = 0; st < 2; ++st)
      for (Op* o : rob[st])
        if (o->need_gather() && !o->granted && o->has_resident && o->resident_since <= t) cand.push_back(o);
    if (cand.empty()) { starve[0] = starve[1] = 0; return; }
    if (t < grant_busy_until) {
      for (int st = 0; st < 2; ++st) {
        bool any = false; for (Op* o : cand) if (o->stream == st) any = true;
        if (any) starve[st] += 1;
      }
      return;
    }
    std::stable_sort(cand.begin(), cand.end(), [](Op* a, Op* b) { return a->arrival < b->arrival; });
    std::vector<Op*> ordered;
    std::vector<Op*> forced;
    for (Op* o : cand) if (t - o->resident_since >= AGE_THRESH) forced.push_back(o);
    bool starved_st[2] = {false, false}; bool any_starved = false;
    for (int st = 0; st < 2; ++st) {
      bool any = false; for (Op* o : cand) if (o->stream == st) any = true;
      if (starve[st] >= STARVE_THRESH && any) { starved_st[st] = true; any_starved = true; }
    }
    if (!forced.empty()) {
      ordered = forced;
      for (Op* o : cand) if (!contains_ptr(forced, o)) ordered.push_back(o);
    } else if (any_starved) {
      for (Op* o : cand) if (starved_st[o->stream]) ordered.push_back(o);
      for (Op* o : cand) if (!starved_st[o->stream]) ordered.push_back(o);
    } else {
      std::vector<Op*> recent;
      for (Op* o : cand) if (o->line() == recent_line) recent.push_back(o);
      if (!recent.empty()) {
        ordered = recent;
        for (Op* o : cand) if (!contains_ptr(recent, o)) ordered.push_back(o);
      } else ordered = cand;
    }
    granted_streams[0] = granted_streams[1] = false;
    for (Op* primary : ordered) if (try_grant(primary, cand, t)) break;
    for (int st = 0; st < 2; ++st) {
      bool any = false; for (Op* o : cand) if (o->stream == st) any = true;
      if (any) { if (granted_streams[st]) starve[st] = 0; else starve[st] += 1; }
      else starve[st] = 0;
    }
  }

  bool try_grant(Op* primary, std::vector<Op*>& cand, int t) {
    std::vector<Op*> before;
    for (Op* o : cand) if (o->granted) before.push_back(o);
    bool r = try_grant_inner(primary, cand, t);
    if (r) {
      MSHR* m = find_mshr(primary->line());
      if (m != nullptr && m->is_pref && !m->pf_counted) {
        m->pf_counted = true; pf_useful(primary->line());
      } else {
        int set; int w = cache_lookup_way(primary->line(), set);
        if (w >= 0 && cache[set][w].pref) { cache[set][w].pref = false; pf_useful(primary->line()); }
      }
      (void)before;
    }
    return r;
  }

  bool try_grant_inner(Op* primary, std::vector<Op*>& cand, int t) {
    int line = primary->line();
    Op* pair = nullptr;
    if (primary->mode == 0) {
      for (Op* o : cand)
        if (o != primary && o->stream != primary->stream && o->mode == 0 && o->line() == line) { pair = o; break; }
    }
    std::vector<Op*> ops;
    ops.push_back(primary);
    if (pair) ops.push_back(pair);
    auto set_granted_streams = [&]() {
      granted_streams[0] = granted_streams[1] = false;
      for (Op* o : ops) granted_streams[o->stream] = true;
    };
    MSHR* m = find_mshr(line);
    if (m) {
      if (int(m->waiters.size() + ops.size()) > WAITER_CAP) return false;
      for (Op* o : ops) {
        o->granted = true; m->waiters.push_back(o);
        if (m->has_done_time) {
          o->has_op_ready = true;
          o->operand_ready = m->bypassed ? m->done_time + INSTALL_LAT : m->done_time;
        }
      }
      recent_line = line;
      if (primary->mode == 1) grant_busy_until = t + 2;
      set_granted_streams(); return true;
    }
    if (primary->mode == 0) {
      std::uint32_t fwd;
      if (find_forward(primary, fwd)) {
        primary->granted = true;
        primary->has_op_ready = true; primary->operand_ready = t + FWD_LAT;
        primary->has_op_value = true; primary->operand_value = fwd;
        recent_line = line;
        set_granted_streams(); return true;
      }
    }
    int set; int w = cache_lookup_way(line, set);
    if (w >= 0) {
      CacheLine& cl = cache[set][w];
      for (Op* o : ops) {
        o->granted = true; o->has_op_ready = true; o->operand_ready = t + HIT_LAT;
        if (o->mode == 0) { o->has_op_value = true; o->operand_value = cl.data[o->word()]; }
        else {
          std::uint32_t nw = cl.data[o->word()] + o->val;
          cl.data[o->word()] = nw; cl.dirty = true;
          o->has_op_value = true; o->operand_value = nw;
          o->has_result = true; o->result = nw;
        }
      }
      touch(set, w); cl.owner = primary->stream;
      recent_line = line;
      if (primary->mode == 1) grant_busy_until = t + 2;
      set_granted_streams(); return true;
    }
    int vbi = vb_lookup(line);
    if (vbi >= 0) {
      int vw = choose_victim(set);
      if (vw < 0) return false;
      VBEntry vbe = vb[vbi];
      vb.erase(vb.begin() + vbi);
      CacheLine& victim = cache[set][vw];
      if (victim.valid) vb.push_back(VBEntry{(victim.tag << 5) | set, victim.data, victim.dirty});
      victim.valid = true; victim.tag = line >> 5; victim.data = vbe.data;
      victim.dirty = vbe.dirty; victim.pending = false; victim.owner = primary->stream;
      // Note: pref flag of victim way is left as-is, matching reference behaviour.
      touch(set, vw);
      for (Op* o : ops) {
        o->granted = true; o->has_op_ready = true; o->operand_ready = t + VB_LAT;
        if (o->mode == 0) { o->has_op_value = true; o->operand_value = victim.data[o->word()]; }
        else {
          std::uint32_t nw = victim.data[o->word()] + o->val;
          victim.data[o->word()] = nw; victim.dirty = true;
          o->has_op_value = true; o->operand_value = nw;
          o->has_result = true; o->result = nw;
        }
      }
      recent_line = line;
      grant_busy_until = t + std::max(1, primary->mode == 1 ? 2 : 1);
      set_granted_streams(); return true;
    }
    // miss allocate
    if (mshrs.size() >= 4) return false;
    int vw = choose_victim(set);
    if (vw < 0) return false;
    CacheLine& victim = cache[set][vw];
    bool had_victim = victim.valid;
    if (victim.valid) {
      if (vb.size() >= 4) {
        VBEntry old = vb[0];
        if (old.dirty && wb_inflight() >= 4) return false;
        vb.erase(vb.begin());
        if (old.dirty) make_wb_req(old.line, old.data, t);
      }
      vb.push_back(VBEntry{(victim.tag << 5) | set, victim.data, victim.dirty});
    }
    victim.valid = false; victim.pending = true; victim.tag = line >> 5;
    victim.dirty = false; victim.data = {}; victim.owner = primary->stream;
    touch(set, vw);
    MSHR* nm = new_mshr(line, set, vw); mshrs.push_back(nm);
    for (Op* o : ops) { o->granted = true; nm->waiters.push_back(o); }
    make_fill_req(nm, t);
    recent_line = line;
    grant_busy_until = t + std::max(had_victim ? 1 : 1, primary->mode == 1 ? 2 : 1);
    if (primary->mode == 1) grant_busy_until = std::max(grant_busy_until, t + 2);
    set_granted_streams(); return true;
  }

  void dram_phase(int t) {
    if (t >= refresh_until && t >= next_refresh && t >= bus_busy_until) {
      refresh_until = t + REF_DUR;
      next_refresh += REF_PERIOD;
      for (int b = 0; b < 4; ++b) {
        bank_open[b] = -1; bank_reserved[b] = nullptr;
        bank_free[b] = std::max(bank_free[b], refresh_until);
      }
      for (DramReq* r : window) if (r->burst_start < 0) { r->prep_start = -1; r->prep_done = -1; }
    }
    bool admitted_client[4] = {false, false, false, false};  // fill, wb, store0, store1
    while (window.size() < 8) {
      std::vector<DramReq*> cands;
      if (!fill_queue.empty() && !admitted_client[0] && fill_queue[0]->visible <= t) cands.push_back(fill_queue[0]);
      if (!wbb.empty() && !admitted_client[1] && wbb[0]->visible <= t) cands.push_back(wbb[0]);
      for (int stx = 0; stx < 2; ++stx)
        if (!store_buf[stx].empty() && !admitted_client[2 + stx] && store_buf[stx][0]->req->visible <= t)
          cands.push_back(store_buf[stx][0]->req);
      if (cands.empty()) break;
      DramReq* r = cands[0];
      for (DramReq* c : cands) if (c->seq < r->seq) r = c;
      r->admitted = t; r->visible = t; window.push_back(r);
      if (r->kind == RK_FILL) { admitted_client[0] = true; erase_ptr(fill_queue, r); }
      else if (r->kind == RK_WB) { admitted_client[1] = true; erase_ptr(wbb, r); }
      else {
        admitted_client[2 + r->store->stream] = true;
        erase_ptr(store_buf[r->store->stream], r->store);
      }
    }
    if (t < refresh_until) return;
    std::vector<DramReq*> visible = window;
    for (DramReq* r : visible) {
      if (r->prep_start >= 0 || r->burst_start >= 0) continue;
      if (r->visible > t) continue;
      if (bank_open[r->bank] != -1 && bank_reserved[r->bank] == nullptr && t - bank_last[r->bank] >= IDLE_CLOSE) bank_open[r->bank] = -1;
      if (bank_reserved[r->bank] != nullptr && bank_reserved[r->bank] != r) continue;
      if (bank_open[r->bank] == r->row) {
        r->prep_start = t; r->prep_done = t; bank_reserved[r->bank] = r;
      } else if (bank_open[r->bank] == -1) {
        int start_t = std::max(t, std::max(bank_free[r->bank], next_act_time));
        r->prep_start = start_t;
        r->prep_done = start_t + (r->kind == RK_FILL ? ACT_LAT_F : ACT_LAT);
        next_act_time = start_t + ACT_SPACING;
        bank_reserved[r->bank] = r;
      } else {
        int start_t = std::max(t, std::max(bank_free[r->bank], next_act_time));
        int pl = (r->kind == RK_FILL) ? FILL_MISS_PREP : MISS_PREP_LAT;
        r->prep_start = start_t; r->prep_done = start_t + pl;
        next_act_time = start_t + ACT_SPACING;
        bank_reserved[r->bank] = r;
      }
    }
    if (t >= bus_busy_until) {
      std::vector<DramReq*> cands;
      for (DramReq* r : visible)
        if (r->prep_done >= 0 && r->prep_done + r->ready_lat <= t && t >= r->bnb && r->burst_start < 0)
          cands.push_back(r);
      if (has_last_dir) {
        std::vector<DramReq*> elig;
        for (DramReq* r : cands) {
          bool is_fill = (r->kind == RK_FILL);
          if (is_fill == last_burst_dir || t >= last_burst_done + (is_fill ? BUS_TURN_WR : BUS_TURN)) elig.push_back(r);
        }
        cands = elig;
      }
      if (!cands.empty()) {
        DramReq* r = cands[0];
        for (DramReq* c : cands) if (c->seq < r->seq) r = c;
        r->burst_start = t; r->done = t + r->burst_len;
        bus_busy_until = r->done + (r->kind == RK_WB ? WB_BUS_EXTRA : 0);
        has_last_dir = true; last_burst_dir = (r->kind == RK_FILL); last_burst_done = r->done;
        bank_open[r->bank] = r->row; bank_free[r->bank] = r->done; bank_last[r->bank] = r->done;
        if (r->kind == RK_FILL && r->mshr) { r->mshr->has_done_time = true; r->mshr->done_time = r->done; }
      }
    }
  }

  void apply_dram_completions(int t) {
    for (DramReq* r : dram_reqs) {
      if (r->completed || r->done < 0 || r->done > t) continue;
      r->completed = true;
      erase_ptr(window, r);
      if (bank_reserved[r->bank] == r) bank_reserved[r->bank] = nullptr;
      bank_free[r->bank] = t;
      bank_last_write[r->bank] = (r->kind != RK_FILL);
      if (r->kind != RK_FILL) bank_write_done[r->bank] = t;
      if (r->kind == RK_STORE) {
        Store* store = r->store; store->done = true;
        dram[store->addr] = store->value;
        int line = store->addr >> 2; int widx = store->addr & 3;
        int set; int w = cache_lookup_way(line, set);
        if (w >= 0) cache[set][w].data[widx] = store->value;
        int vbi = vb_lookup(line);
        if (vbi >= 0) vb[vbi].data[widx] = store->value;
        erase_ptr(pending_stores, store);
        erase_ptr(store_buf[store->stream], store);
      } else if (r->kind == RK_WB) {
        int base = r->addr;
        for (int i = 0; i < 4; ++i) dram[base + i] = r->data[i];
        erase_ptr(wbb, r);
      } else {
        MSHR* m = r->mshr; int base = r->addr;
        for (int i = 0; i < 4; ++i) m->return_data[i] = dram[base + i];
        m->has_return = true;
        m->has_done_time = true; m->done_time = t;
      }
    }
  }

  void apply_fill_returns(int t) {
    std::vector<MSHR*> snapshot = mshrs;
    for (MSHR* m : snapshot) {
      if (!m->has_done_time || m->done_time > t || !m->has_return) continue;
      if (!m->bypassed) {
        m->bypassed = true;
        std::array<std::uint32_t, 4> data = m->return_data;
        bool dirty = false;
        for (Op* o : m->waiters) {
          o->has_op_ready = true; o->operand_ready = m->done_time;
          if (o->mode == 0) { o->has_op_value = true; o->operand_value = data[o->word()]; }
          else if (o->mode == 1) {
            std::uint32_t nw = data[o->word()] + o->val;
            data[o->word()] = nw; dirty = true;
            o->has_op_value = true; o->operand_value = nw;
            o->has_result = true; o->result = nw;
          }
        }
        m->final_data = data; m->dirty_flag = dirty;
      } else if (t >= m->done_time + INSTALL_LAT) {
        std::array<std::uint32_t, 4> data = m->final_data;
        bool dirty = m->dirty_flag;
        for (Op* o : m->waiters) {
          if (!o->has_op_value) {
            o->has_op_ready = true; o->operand_ready = m->done_time + INSTALL_LAT;
            if (o->mode == 0) { o->has_op_value = true; o->operand_value = data[o->word()]; }
            else if (o->mode == 1) {
              std::uint32_t nw = data[o->word()] + o->val;
              data[o->word()] = nw; dirty = true;
              o->has_op_value = true; o->operand_value = nw;
              o->has_result = true; o->result = nw;
            }
          }
        }
        CacheLine& cl = cache[m->set][m->way];
        cl.valid = true; cl.pending = false; cl.tag = m->line >> 5;
        cl.data = data; cl.dirty = dirty;
        cl.pref = m->is_pref && !m->pf_counted;
        erase_ptr(mshrs, m);
        {
          std::vector<Op*> of;
          for (int st2 = 0; st2 < 2; ++st2)
            for (Op* o : rob[st2])
              if (o->need_gather() && !o->granted && o->line() == m->line) of.push_back(o);
          std::stable_sort(of.begin(), of.end(), [](Op* a, Op* b) { return a->arrival < b->arrival; });
          for (Op* o : of) {
            if (o->mode == 1) break;
            o->granted = true;
            o->has_op_ready = true; o->operand_ready = m->done_time + INSTALL_LAT + HIT_LAT;
            o->has_op_value = true; o->operand_value = cl.data[o->word()];
          }
        }
      }
    }
  }

  void exec_phase(int t) {
    for (int st = 0; st < 2; ++st) {
      while (t >= mult_busy[st]) {
        Op* nxt = nullptr;
        for (Op* o : rob[st]) if (!o->exec_started) { nxt = o; break; }
        if (nxt == nullptr) break;
        if (!nxt->has_op_ready || nxt->operand_ready > t) break;
        nxt->exec_started = true;
        int dur = 0;
        if (nxt->is_empty) {
          dur = 1; nxt->has_result = true; nxt->result = 0; acc[st] = 0;
        } else if (nxt->mode == 1) {
          dur = 0;
          if (nxt->val == 0) { nxt->has_result = true; nxt->result = 0; }
          else if (!nxt->has_result) { nxt->has_result = true; nxt->result = nxt->operand_value; }
        } else {
          if (nxt->val == 0) {
            if (nxt->is_final) {
              dur = 1; nxt->has_result = true; nxt->result = acc[st]; acc[st] = 0;
            } else { dur = 0; nxt->has_result = true; nxt->result = 0; }
          } else {
            dur = mult_cycles(nxt->val) + (nxt->is_final ? 1 : 0);
            std::uint32_t prod = nxt->operand_value * nxt->val;
            acc[st] += prod;
            nxt->has_result = true; nxt->result = nxt->is_final ? acc[st] : prod;
            if (nxt->is_final) acc[st] = 0;
          }
        }
        nxt->has_exec_done = true; nxt->exec_done = t + dur;
        if (((nxt->is_final && nxt->mode != 1) || nxt->is_empty) && nxt->fwd_store == nullptr) {
          auto snew = std::make_unique<Store>();
          snew->stream = st; snew->addr = int(nxt->dst & 0x1ffff);
          snew->value = nxt->is_empty ? 0 : (nxt->has_result ? nxt->result : 0);
          snew->enqueue = t + 1;
          nxt->fwd_store = snew.get();
          store_pool.push_back(std::move(snew));
          pending_stores.push_back(nxt->fwd_store);
        }
        mult_busy[st] = t + dur;
        if (dur > 0) break;
      }
    }
  }

  int retire_phase(int t) {
    int retired_now = 0;
    for (int st = 0; st < 2; ++st) {
      if (rob[st].empty()) continue;
      Op* o = rob[st].front();
      if (!o->has_exec_done || o->exec_done > t) continue;
      bool is_store_row = (o->is_final && o->mode != 1) || o->is_empty;
      if (is_store_row && store_buf[st].size() >= 4) continue;
      rob[st].pop_front();
      std::uint32_t res = o->has_result ? o->result : 0;
      digest[st] = rotl5(digest[st]) ^ res;
      retired[st] += 1; total_retired += 1; retired_now += 1;
      if (is_store_row) {
        Store* sp = o->fwd_store;
        if (sp == nullptr) {
          std::uint32_t val = o->is_empty ? 0 : (o->has_result ? o->result : 0);
          auto s = std::make_unique<Store>();
          s->stream = st; s->addr = int(o->dst & 0x1ffff); s->value = val; s->enqueue = t + 1;
          sp = s.get();
          store_pool.push_back(std::move(s));
          pending_stores.push_back(sp);
        }
        store_buf[st].push_back(sp);
        make_store_req(sp, t + 1);
      }
    }
    return retired_now;
  }
};

}  // namespace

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
  std::vector<std::uint32_t> data(0x20000U, 0U);
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = load_le32(data_.data() + 4U * i);
  std::array<std::vector<RowDef>, 2> rows;
  for (int stream = 0; stream < 2; ++stream) {
    const std::uint8_t* csr = (stream == 0 ? csr0_ : csr1_).data();
    auto word = [&](std::uint32_t index) -> std::uint32_t {
      if (index >= 8192U) return 0U;
      return load_le32(csr + 4U * index);
    };
    std::uint32_t row_base = stream_regs_[3 * stream];
    std::uint32_t num_rows = stream_regs_[3 * stream + 1];
    std::uint32_t ent_base = stream_regs_[3 * stream + 2];
    if (num_rows > 4096U) num_rows = 4096U;
    for (std::uint32_t r = 0; r < num_rows; ++r) {
      std::uint32_t header = row_base + r;
      if (header >= 4096U) break;
      std::uint32_t lo = word(2U * header), hi = word(2U * header + 1U);
      RowDef row;
      row.mode = int((lo >> 17) & 3U);
      row.dst = lo & 0x1ffffU;
      std::uint32_t ent_off = (hi >> 16) & 0xffffU;
      std::uint32_t nnz = hi & 0xffffU;
      for (std::uint32_t k = 0; k < nnz; ++k) {
        std::uint32_t entry = ent_base + ent_off + k;
        EntryDef e;
        if (entry < 4096U) {
          std::uint32_t elo = word(2U * entry), ehi = word(2U * entry + 1U);
          e.operand = int(elo & 0x1ffffU);
          e.tag = int((elo >> 17) & 31U);
          e.val = ehi;
        }
        row.entries.push_back(e);
      }
      rows[stream].push_back(std::move(row));
    }
  }
  Sim sim(std::move(data), std::move(rows));
  sim.run();
  pending_checkpoints_.clear();
  for (auto& c : sim.ckpts) pending_checkpoints_.push_back(Checkpoint{c.delta, c.d0, c.d1});
  checkpoint_shadow_ = {};
  total_ops_ = std::uint32_t(sim.total_retired);
  digest_[0] = sim.digest[0];
  digest_[1] = sim.digest[1];
  cycles = std::uint32_t(sim.last_ckpt_time);
  last_cycles_ = cycles;
  status_ &= ~1U;
  status_ |= 2U;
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
