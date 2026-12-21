#include "device_vp.h"
#include <algorithm>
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


namespace sim {

constexpr std::uint32_t M32 = 0xffffffffu;
inline std::uint32_t rotl5(std::uint32_t x) { return (x << 5) | (x >> 27); }
inline int mul_cycles(std::uint32_t val) {
  if (val == 0) return 0;
  std::int64_t a = (std::int64_t)(std::int32_t)val;
  if (a < 0) a = -a;
  if (a <= 0xff) return 1;
  if (a <= 0xffff) return 2;
  if (a <= 0xffffff) return 3;
  return 4;
}

struct MSHR;
struct DramReq;

enum GatherState { G_NONE, G_NEED, G_WAIT_FILL, G_WAIT_LINE, G_WAIT_MSHR, G_UPD_PENDING, G_DONE };

struct Item {
  int stream = 0, idx = 0, row = 0, mode = 0, dst = 0;
  std::int32_t operand = 0;
  std::uint32_t val = 0;
  int tag = 0;
  bool final = false, empty = false;
  int gather_state = G_NONE;
  int gather_done_t = -1; bool has_gather_done_t = false;
  std::uint32_t operand_val = 0, result = 0;
  int exec_done_t = -1; bool has_exec_done_t = false;
  int mul_done_t = -1; bool has_mul_done_t = false;
  bool store_done = false;
  int store_ready_t = 0;
  bool replay = false;
  int line = -1, word = 0;
  MSHR* mshr = nullptr;
  bool retired = false;
  int retire_t = 0, arrival = 0, lookup_not_before = 0;
  std::uint32_t is_upd_result = 0, seq_operand = 0;
  int disp_t = 0, fifo_t = 0;
};

struct CacheLine {
  bool valid = false; int line = -1;
  std::array<std::uint32_t,4> data{};
  bool dirty = false; int owner = 0; int age = 0;
};

struct StoreEntry {
  int addr = 0; std::uint32_t value = 0; int stream = 0; int ready_t = 0;
  DramReq* req = nullptr;
};
struct WbbEntry {
  int line = 0; std::array<std::uint32_t,4> data{};
  DramReq* req = nullptr;
};
struct VBEntry {
  int line = 0; std::array<std::uint32_t,4> data{};
  bool dirty = false; int owner = 0;
};
struct Reservation {
  int line = 0; int gen_t = 0; int state = 0; //0 pending 1 filling 2 buffered
  std::array<std::uint32_t,4> data{};
  DramReq* req = nullptr;
};

struct MSHR {
  int line; std::vector<Item*> waiters; DramReq* req = nullptr; int slots = 0;
  explicit MSHR(int l): line(l) {}
};

enum ReqKind { RK_FILL, RK_PREFETCH, RK_STORE, RK_WB };
enum ReqState { RS_PENDING, RS_COL, RS_DONE };

struct DramReq {
  int kind = RK_FILL; int line = 0; int addr = 0;
  int bank = 0, row = 0, col = 0;
  int arrival = 0; int seq = 0;
  MSHR* mshr = nullptr; StoreEntry* store_entry = nullptr; WbbEntry* wbb_entry = nullptr;
  std::array<std::uint32_t,4> data{};
  int state = RS_PENDING; int col_t = 0; int burst_end = 0; int client = 0; bool evdelay = false; bool boost = false;
};

struct Bank { int open_row = -1; int ready_col = 0, ready_pre = 0, ready_act = 0; int last_col = -1000, last_act = -1000; int last_wr = 0; int act_hist[4] = {-100000,-100000,-100000,-100000}; int act_n = 0; };
struct Trainer { bool valid = false; int tag = -1; int last = 0; int stride = 0; int rep = 0; };
struct PendInstall { int due; DramReq* r; std::array<std::uint32_t,4> data; };
struct PendUpd { int due; Item* it; int line; };
struct Ckpt { std::uint32_t delta, d0, d1; };

struct Sim {
  // parameters
  static constexpr int FETCH_START = 1, HIT_LATENCY = 2, VB_LATENCY = 7, VB_PORT = 1, PREF_BUF_LATENCY = 11;
  static constexpr int UPD_LATENCY = 3, UPD_PORT = 2, INSTALL_LATENCY = 1;
  static constexpr int CAS = 7, CAS_W = 4, STORE_DRAIN_INTERVAL = 2;
  static constexpr int TRP = 3, TRCD = 3, TRTP = 8, TWR = 2;
  static constexpr int BURST_LINE = 8, BURST_WORD = 2, IDLE_CLOSE = 48;
  static constexpr int REFRESH_PERIOD = 1024, REFRESH_FIRST = 2048, REFRESH_DUR = 10, FWD_LATENCY = 2;
  static constexpr int PROM_PORT_COST = 5;

  std::vector<std::uint32_t> mem;
  std::vector<Item> items_storage[2];
  std::vector<Item*> items[2];
  int total_ops = 0;
  int fetch_ptr[2] = {0,0}; bool hdr_done[2] = {false,false};
  std::deque<Item*> fifo[2], rob[2];
  std::uint32_t acc[2] = {0,0}, digest[2] = {0,0};
  int retired_count[2] = {0,0};
  int mul_busy_until[2] = {0,0};
  Item* mul_item[2] = {nullptr,nullptr};
  std::deque<StoreEntry*> storebuf[2];
  std::vector<Item*> gather;
  CacheLine cache[32][4];
  int cache_age_counter = 0;
  std::vector<VBEntry*> vb;
  std::vector<MSHR*> mshrs;
  std::deque<WbbEntry*> wbb;
  std::vector<DramReq*> dram_reqs, dram_inflight;
  int req_seq = 0;
  Bank banks[4];
  int bus_free = 0, cmd_busy_until = 0;
  int refresh_due = REFRESH_FIRST, refresh_busy_until = 0, refresh_debt = 0;
  std::vector<Ckpt> ckpts;
  int next_boundary = 128, prev_ckpt_t = 0;
  int t = 0;
  int admit_rr = 0, cache_port_free = 0;
  int exec_used_t[2] = {-1,-1};
  int next_store_drain[2] = {0,0};
  int last_grant_line = -1;
  Trainer trainer[8];
  std::vector<Reservation*> reservations;
  bool set_marks[32] = {};
  int debt = 0;
  std::vector<PendUpd> pending_upd;
  std::vector<PendInstall> pending_installs;
  // ownership pools
  std::vector<std::unique_ptr<MSHR>> mshr_pool;
  std::vector<std::unique_ptr<DramReq>> req_pool;
  std::vector<std::unique_ptr<StoreEntry>> store_pool;
  std::vector<std::unique_ptr<WbbEntry>> wbb_pool;
  std::vector<std::unique_ptr<VBEntry>> vb_pool;
  std::vector<std::unique_ptr<Reservation>> res_pool;

  static void bankrow_of_addr(int addr, int& b, int& r, int& c) { b = (addr >> 15) & 3; r = (addr >> 8) & 0x7f; c = addr & 0xff; }
  static void bankrow_of_line(int line, int& b, int& r, int& c) { bankrow_of_addr(line << 2, b, r, c); }

  CacheLine* cache_lookup(int line) {
    int s = line & 31;
    for (int w = 0; w < 4; w++) if (cache[s][w].valid && cache[s][w].line == line) return &cache[s][w];
    return nullptr;
  }
  void touch(CacheLine* cl) { cl->age = ++cache_age_counter; }
  int choose_way(int line) {
    int s = line & 31;
    for (int i = 0; i < 4; i++) if (!cache[s][i].valid) return i;
    int best = 0; for (int i = 1; i < 4; i++) if (cache[s][i].age < cache[s][best].age) best = i;
    return best;
  }
  VBEntry* vb_find(int line) { for (auto* e : vb) if (e->line == line) return e; return nullptr; }
  DramReq* new_req() { req_pool.push_back(std::make_unique<DramReq>()); auto* r = req_pool.back().get(); r->arrival = t; r->seq = ++req_seq; dram_reqs.push_back(r); return r; }
  void enqueue_writeback(int line, const std::array<std::uint32_t,4>& data) {
    wbb_pool.push_back(std::make_unique<WbbEntry>()); auto* e = wbb_pool.back().get();
    e->line = line; e->data = data; wbb.push_back(e);
    int b,r,c; bankrow_of_line(line,b,r,c);
    auto* req = new_req(); req->kind = RK_WB; req->line = line; req->addr = line << 2; req->bank=b; req->row=r; req->col=c; req->client=1; req->wbb_entry=e; req->data=data;
    e->req = req;
  }
  void vb_insert(int line, const std::array<std::uint32_t,4>& data, bool dirty, int owner) {
    if (auto* e = vb_find(line)) { e->data = data; e->dirty = dirty; e->owner = owner; return; }
    if ((int)vb.size() >= 4) { auto* old = vb.front(); vb.erase(vb.begin()); if (old->dirty) enqueue_writeback(old->line, old->data); }
    vb_pool.push_back(std::make_unique<VBEntry>()); auto* e = vb_pool.back().get();
    e->line=line; e->data=data; e->dirty=dirty; e->owner=owner; vb.push_back(e);
  }
  CacheLine* install_line(int line, const std::array<std::uint32_t,4>& data, bool dirty, int owner, VBEntry* from_vb = nullptr) {
    int s = line & 31; int way = choose_way(line); CacheLine* cl = &cache[s][way];
    if (from_vb) {
      if (cl->valid) { from_vb->line = cl->line; from_vb->data = cl->data; from_vb->dirty = cl->dirty; from_vb->owner = cl->owner; }
      else { auto it = std::find(vb.begin(), vb.end(), from_vb); if (it != vb.end()) vb.erase(it); }
    } else {
      if (cl->valid && cl->line != line) vb_insert(cl->line, cl->data, cl->dirty, cl->owner);
    }
    cl->valid = true; cl->line = line; cl->data = data; cl->dirty = dirty; cl->owner = owner; touch(cl);
    return cl;
  }
  MSHR* find_mshr(int line) { for (auto* m : mshrs) if (m->line == line) return m; return nullptr; }
  Reservation* find_reservation(int line) { for (auto* r : reservations) if (r->line == line) return r; return nullptr; }
  void remove_reservation(Reservation* r) { auto it = std::find(reservations.begin(), reservations.end(), r); if (it != reservations.end()) reservations.erase(it); }

  // prefetcher
  void generate_prefetch(int target) {
    if (target < 0 || target >= 0x8000) return;
    if (cache_lookup(target)) return;
    if (find_mshr(target)) return;
    if (vb_find(target)) return;
    if (find_reservation(target)) return;
    int cnt = 0; for (auto* r : reservations) if (r->state <= 2) cnt++;
    if (cnt >= 4) return;
    if (debt >= 7) return;
    set_marks[target & 31] = true; debt++;
    res_pool.push_back(std::make_unique<Reservation>()); auto* r = res_pool.back().get();
    r->line = target; r->gen_t = t; r->state = 0; reservations.push_back(r);
    issue_reservations();
  }
  void train_miss(Item* item) {
    if (item->mode == 2) return;
    Trainer& tr = trainer[item->tag & 7]; int line = item->line;
    if (!tr.valid || tr.tag != item->tag) { tr.valid = true; tr.tag = item->tag; tr.last = line; tr.stride = 0; tr.rep = 0; return; }
    int d = line - tr.last;
    if (d == 0 || d < -8 || d > 7) { tr.stride = 0; tr.rep = 0; }
    else if (d == tr.stride) tr.rep++;
    else { tr.stride = d; tr.rep = 1; }
    tr.last = line;
    if (tr.rep >= 2 && tr.stride != 0) { int target = line + tr.stride; tr.rep = 1; generate_prefetch(target); }
  }
  void issue_reservations() {
    for (auto* res : reservations) {
      if (res->state != 0) continue;
      int b,r,c; bankrow_of_line(res->line,b,r,c);
      auto* req = new_req(); req->kind = RK_PREFETCH; req->line = res->line; req->addr = res->line << 2; req->bank=b; req->row=r; req->col=c; req->client=0;
      res->req = req; res->state = 1;
    }
  }
  int promote_buffered(int except_line = -1) {
    int n0 = (int)reservations.size();
    for (auto* res : std::vector<Reservation*>(reservations)) {
      if (res->state == 2 && res->line != except_line) {
        if (!cache_lookup(res->line)) {
          if (auto* e = vb_find(res->line)) { auto it = std::find(vb.begin(), vb.end(), e); vb.erase(it); }
          install_line(res->line, res->data, false, 0);
        }
        remove_reservation(res);
        if (debt > 0) debt--;
      }
    }
    return n0 - (int)reservations.size();
  }

  // frontend
  void step_fetch() {
    for (int si = 0; si < 2; si++) {
      if (t < FETCH_START) continue;
      if (fetch_ptr[si] < (int)items[si].size() && (int)fifo[si].size() < 8) {
        Item* it = items[si][fetch_ptr[si]];
        Item* prev = fetch_ptr[si] > 0 ? items[si][fetch_ptr[si] - 1] : nullptr;
        bool is_start = (!prev || prev->row != it->row) && !it->empty;
        if (is_start && !hdr_done[si]) { hdr_done[si] = true; continue; }
        hdr_done[si] = false;
        fetch_ptr[si]++;
        it->fifo_t = t; fifo[si].push_back(it);
      }
    }
  }
  static bool needs_gather(Item* it) { return !it->empty && it->val != 0 && (it->mode == 0 || it->mode == 1); }
  void step_dispatch() {
    // resident slots: wait_fill items share one slot per MSHR
    int resident = 0; std::vector<MSHR*> seen_m;
    for (auto* it0 : gather) {
      if (it0->gather_state == G_WAIT_FILL && it0->mshr) {
        if (std::find(seen_m.begin(), seen_m.end(), it0->mshr) != seen_m.end()) continue;
        seen_m.push_back(it0->mshr); resident++;
      } else resident++;
    }
    int free_slots = 8 - resident;
    std::vector<int> candidates;
    for (int si = 0; si < 2; si++) if (!fifo[si].empty() && (int)rob[si].size() < 8 && needs_gather(fifo[si].front())) candidates.push_back(si);
    bool admitted[2] = {false,false};
    if (free_slots >= 2) { for (int c : candidates) admitted[c] = true; }
    else if (free_slots == 1 && !candidates.empty()) {
      if (candidates.size() == 1) admitted[candidates[0]] = true;
      else {
        int chosen = (std::find(candidates.begin(), candidates.end(), admit_rr) != candidates.end()) ? admit_rr : candidates[0];
        admitted[chosen] = true; admit_rr = 1 - chosen;
      }
    }
    for (int si = 0; si < 2; si++) {
      if (fifo[si].empty() || (int)rob[si].size() >= 8) continue;
      Item* it = fifo[si].front();
      if (needs_gather(it) && !admitted[si]) continue;
      fifo[si].pop_front(); it->disp_t = t; it->arrival = t; rob[si].push_back(it);
      if (fetch_ptr[si] >= (int)items[si].size() && fifo[si].empty()) promote_buffered();
      if (needs_gather(it)) { it->gather_state = G_NEED; it->lookup_not_before = t + 1; gather.push_back(it); }
      else {
        it->gather_state = G_DONE; it->gather_done_t = t; it->has_gather_done_t = true;
        if (it->val == 0 && !it->empty) promote_buffered();
      }
    }
  }

  // gather
  bool storebuf_find(int addr, int stream, std::uint32_t& value) {
    int order[2] = {stream, 1 - stream};
    for (int k = 0; k < 2; k++) {
      auto& dq = storebuf[order[k]];
      for (auto it = dq.rbegin(); it != dq.rend(); ++it) if ((*it)->addr == addr) { value = (*it)->value; return true; }
    }
    DramReq* best = nullptr;
    for (auto* r : dram_reqs) if (r->kind == RK_STORE && r->store_entry && r->store_entry->addr == addr) { if (!best || r->seq > best->seq) best = r; }
    if (best) { value = best->store_entry->value; return true; }
    return false;
  }
  void gather_remove(Item* it) { auto i = std::find(gather.begin(), gather.end(), it); if (i != gather.end()) gather.erase(i); }
  void complete_gather_item(Item* it, std::uint32_t value, int done_t) {
    if (it->mode == 0) value = it->seq_operand;
    it->operand_val = value; it->gather_state = G_DONE; it->gather_done_t = done_t; it->has_gather_done_t = true;
    gather_remove(it);
  }
  static bool item_order(Item* a, Item* b) {
    if (a->arrival != b->arrival) return a->arrival < b->arrival;
    if (a->stream != b->stream) return a->stream < b->stream;
    return a->idx < b->idx;
  }
  void step_gather() {
    if (t < cache_port_free) return;
    Item* cand[2] = {nullptr,nullptr};
    for (int si = 0; si < 2; si++) {
      Item* best = nullptr;
      for (auto* it : gather) if (it->stream == si && it->gather_state == G_NEED && it->lookup_not_before <= t) {
        if (!best || it->arrival < best->arrival || (it->arrival == best->arrival && it->idx < best->idx)) best = it;
      }
      cand[si] = best;
    }
    Item* primary = nullptr;
    for (int si = 0; si < 2; si++) if (cand[si]) { if (!primary || item_order(cand[si], primary)) primary = cand[si]; }
    if (!primary) return;
    int promoted_this_grant = 0;
    if (primary->line != last_grant_line) {
      promoted_this_grant = promote_buffered(primary->line);
      last_grant_line = primary->line;
    }
    int addr = primary->mode != 2 ? primary->operand : 0;
    std::uint32_t sbv = 0;
    bool has_sb = (primary->mode == 0 || primary->mode == 1) && storebuf_find(addr, primary->stream, sbv);
    if (has_sb && primary->mode == 0) {
      cache_port_free = t + 1;
      complete_gather_item(primary, sbv, t + FWD_LATENCY);
      return;
    }
    int line = primary->line;
    std::vector<Item*> group; group.push_back(primary);
    if (primary->mode == 0 && !primary->replay) {
      bool seen_s[2] = {false,false}; seen_s[primary->stream] = true;
      std::vector<Item*> sorted = gather; std::sort(sorted.begin(), sorted.end(), item_order);
      for (auto* it : sorted) {
        if (it == primary || seen_s[it->stream]) continue;
        if (it->mode == 0 && !it->replay && it->gather_state == G_NEED && it->line == line && it->lookup_not_before <= t) {
          std::uint32_t dummy;
          if (!storebuf_find(it->operand, it->stream, dummy)) { group.push_back(it); seen_s[it->stream] = true; }
        }
      }
      std::sort(group.begin(), group.end(), item_order);
    }
    if (CacheLine* cl = cache_lookup(line)) {
      touch(cl); last_grant_line = line;
      if (primary->mode == 1) {
        cache_port_free = t + UPD_PORT;
        primary->gather_state = G_UPD_PENDING; primary->gather_done_t = t + UPD_LATENCY; primary->has_gather_done_t = true;
        pending_upd.push_back({t + UPD_LATENCY, primary, line});
        gather_remove(primary);
      } else {
        cache_port_free = t + (primary->replay ? 2 : 1) + (promoted_this_grant ? PROM_PORT_COST : 0);
        auto data = cl->data;
        for (auto* it : group) complete_gather_item(it, data[it->word], t + HIT_LATENCY + (primary->replay ? 2 : 0));
      }
      return;
    }
    Reservation* res = find_reservation(line);
    if (res && res->state == 2) {
      cache_port_free = t + VB_PORT;
      auto data = res->data;
      if (auto* e = vb_find(line)) { auto it = std::find(vb.begin(), vb.end(), e); vb.erase(it); }
      install_line(line, data, false, primary->stream);
      remove_reservation(res);
      if (debt > 0) debt--;
      if (primary->mode == 1) {
        primary->gather_state = G_UPD_PENDING; primary->gather_done_t = t + PREF_BUF_LATENCY + 1; primary->has_gather_done_t = true;
        pending_upd.push_back({primary->gather_done_t, primary, line});
        gather_remove(primary);
      } else for (auto* it : group) complete_gather_item(it, data[it->word], t + PREF_BUF_LATENCY);
      return;
    }
    if (VBEntry* vbe = vb_find(line)) {
      cache_port_free = t + VB_PORT;
      auto data = vbe->data; bool dirty = vbe->dirty;
      install_line(line, data, dirty, primary->stream, vbe);
      if (primary->mode == 1) {
        primary->gather_state = G_UPD_PENDING; primary->gather_done_t = t + VB_LATENCY + 1; primary->has_gather_done_t = true;
        pending_upd.push_back({primary->gather_done_t, primary, line});
        gather_remove(primary);
      } else for (auto* it : group) complete_gather_item(it, data[it->word], t + VB_LATENCY);
      return;
    }
    promote_buffered();
    for (auto* res : reservations) if (res->state == 1 && res->req) res->req->boost = true;
    issue_reservations();
    train_miss(primary);
    set_marks[line & 31] = false;
    MSHR* m = find_mshr(line);
    if (!m) {
      if ((int)mshrs.size() >= 4) {
        cache_port_free = t + 1;
        for (auto* it : group) it->gather_state = G_WAIT_MSHR;
        if (primary->mode == 1) primary->gather_state = G_WAIT_MSHR;
        return;
      }
      mshr_pool.push_back(std::make_unique<MSHR>(line)); m = mshr_pool.back().get(); mshrs.push_back(m);
      if (res && res->state == 1 && res->req) {
        res->req->kind = RK_FILL; res->req->mshr = m; m->req = res->req; remove_reservation(res);
        if (debt > 0) debt--;
      } else {
        if (res && res->state == 0) { remove_reservation(res); if (debt > 0) debt--; }
        int b,r,c; bankrow_of_line(line,b,r,c);
        auto* req = new_req(); req->kind = RK_FILL; req->line = line; req->addr = line << 2; req->bank=b; req->row=r; req->col=c; req->client=0; req->mshr=m;
        m->req = req;
      }
    }
    cache_port_free = t + 1;
    std::vector<Item*> cand_items = (primary->mode == 0) ? group : std::vector<Item*>{primary};
    if (m->slots < 4) {
      m->slots++;
      for (auto* it : cand_items) {
        if (std::find(m->waiters.begin(), m->waiters.end(), it) == m->waiters.end()) {
          m->waiters.push_back(it); it->mshr = m; it->gather_state = G_WAIT_FILL;
        }
      }
    } else for (auto* it : cand_items) it->gather_state = G_WAIT_LINE;
  }

  void step_pending() {
    for (size_t i = 0; i < pending_upd.size();) {
      auto pu = pending_upd[i];
      if (pu.due <= t) {
        pending_upd.erase(pending_upd.begin() + i);
        Item* it = pu.it;
        if (CacheLine* cl = cache_lookup(pu.line)) {
          cl->data[it->word] = (cl->data[it->word] + it->val) & M32; cl->dirty = true; cl->owner = it->stream; touch(cl);
        } else {
          mem[it->operand] = (mem[it->operand] + it->val) & M32;
        }
        std::uint32_t nv = it->seq_operand;
        it->result = nv; it->is_upd_result = nv; it->operand_val = nv; it->gather_state = G_DONE; it->gather_done_t = pu.due; it->has_gather_done_t = true;
      } else i++;
    }
  }

  // DRAM
  std::vector<DramReq*> dram_window() {
    std::vector<DramReq*> p;
    for (auto* r : dram_reqs) if (r->state == RS_PENDING) p.push_back(r);
    std::sort(p.begin(), p.end(), [](DramReq* a, DramReq* b){ return a->seq < b->seq; });
    bool any_dem = false;
    for (auto* r : p) if (r->kind != RK_PREFETCH) any_dem = true;
    if (any_dem) { std::vector<DramReq*> q; for (auto* r : p) if (r->kind != RK_PREFETCH || r->boost) q.push_back(r); p = q; }
    if (p.size() > 2) p.resize(2);
    std::vector<DramReq*> win;
    for (auto* r : p) {
      bool seen = false;
      for (auto* w : win) if (w->client == r->client && w->bank == r->bank) seen = true;
      if (!seen) win.push_back(r);
    }
    std::sort(win.begin(), win.end(), [](DramReq* a, DramReq* b){ return a->seq < b->seq; });
    return win;
  }
  void step_dram() {
    if (t >= refresh_due) { refresh_debt++; refresh_due += REFRESH_PERIOD; }
    if (t < refresh_busy_until) return;
    if (refresh_debt > 0) {
      if (bus_free <= t) {
        for (auto& b : banks) { b.open_row = -1; b.ready_act = t + REFRESH_DUR; }
        refresh_busy_until = t + REFRESH_DUR; refresh_debt--;
      }
      return;
    }
    for (int bi = 0; bi < 4; bi++) {
      Bank& b = banks[bi];
      if (b.open_row >= 0 && t - std::max(b.last_col, b.last_act) >= IDLE_CLOSE) {
        bool any = false; for (auto* r : dram_reqs) if (r->bank == bi) any = true;
        if (!any) { b.open_row = -1; b.ready_act = std::max(b.ready_act, t); }
      }
    }
    if (t < cmd_busy_until) return;
    {
      bool any_demand = false;
      for (auto* r : dram_reqs) if (r->kind != RK_PREFETCH) any_demand = true;
      if (!any_demand) issue_reservations();
    }
    auto win = dram_window();
    if (win.empty()) return;
    DramReq* oldest_bank[4] = {nullptr,nullptr,nullptr,nullptr};
    for (auto* r : win) if (!oldest_bank[r->bank]) oldest_bank[r->bank] = r;
    std::vector<DramReq*> ready;
    for (auto* r : win) {
      Bank& b = banks[r->bank];
      int cas_r = (r->kind == RK_STORE || r->kind == RK_WB) ? CAS_W : CAS;
      if (b.open_row == r->row && b.ready_col <= t && r->state != RS_COL && bus_free <= t + cas_r) {
        int iswr = (r->kind == RK_STORE || r->kind == RK_WB) ? 1 : 0;
        if (iswr == 0 && b.last_wr == 1 && t < b.last_col + 2) continue;
        if (iswr == 1 && b.last_wr == 0 && b.last_col > -100 && t < b.last_col + 1) continue;
        ready.push_back(r);
      }
    }
    if (!ready.empty()) {
      auto* r = *std::min_element(ready.begin(), ready.end(), [](DramReq* a, DramReq* b){ return a->seq < b->seq; });
      Bank& b = banks[r->bank];
      int burst_len = r->kind == RK_STORE ? BURST_WORD : (r->kind == RK_WB ? 15 : BURST_LINE);
      int start = std::max(t + ((r->kind == RK_STORE || r->kind == RK_WB) ? CAS_W : CAS), bus_free);
      r->state = RS_COL; r->col_t = t; r->burst_end = start + burst_len;
      bus_free = r->burst_end; b.last_col = t; b.last_wr = (r->kind == RK_STORE || r->kind == RK_WB) ? 1 : 0; b.ready_col = t + 1;
      b.ready_pre = std::max(b.ready_pre, (r->kind == RK_STORE || r->kind == RK_WB) ? (r->burst_end + TWR) : (t + TRTP));
      cmd_busy_until = t + 2;
      dram_inflight.push_back(r);
      return;
    }
    for (auto* r : win) {
      Bank& b = banks[r->bank];
      if (b.act_n >= 4 && t < b.act_hist[b.act_n % 4] + 68) continue;
      if (b.open_row < 0 && b.ready_act <= t) {
        b.act_hist[b.act_n % 4] = t; b.act_n++;
        b.open_row = r->row; b.ready_col = t + TRCD; b.last_act = t; b.ready_pre = std::max(b.ready_pre, t);
        cmd_busy_until = t + 1; return;
      }
    }
    for (auto* r : win) {
      if (oldest_bank[r->bank] != r) continue;
      Bank& b = banks[r->bank];
      if (b.open_row >= 0 && b.open_row != r->row && b.ready_pre <= t) {
        b.open_row = -1; b.ready_act = t + TRP;
        cmd_busy_until = t + 2; return;
      }
    }
  }
  void step_dram_completions() {
    for (size_t i = 0; i < dram_inflight.size();) {
      DramReq* r = dram_inflight[i];
      if (r->burst_end <= t) {
        dram_inflight.erase(dram_inflight.begin() + i); r->state = RS_DONE;
        auto it = std::find(dram_reqs.begin(), dram_reqs.end(), r); if (it != dram_reqs.end()) dram_reqs.erase(it);
        if (r->kind == RK_FILL) {
          std::array<std::uint32_t,4> data;
          for (int k = 0; k < 4; k++) data[k] = mem[(r->line << 2) + k];
          for (int si = 0; si < 2; si++) for (auto* e : storebuf[si]) if ((e->addr >> 2) == r->line) data[e->addr & 3] = e->value;
          pending_installs.push_back({t + INSTALL_LATENCY, r, data});
        } else if (r->kind == RK_PREFETCH) {
          std::array<std::uint32_t,4> data;
          for (int k = 0; k < 4; k++) data[k] = mem[(r->line << 2) + k];
          if (Reservation* res = find_reservation(r->line)) { res->state = 2; res->data = data; }
        } else if (r->kind == RK_STORE) {
          StoreEntry* e = r->store_entry; mem[e->addr] = e->value;
          if (CacheLine* cl = cache_lookup(e->addr >> 2)) cl->data[e->addr & 3] = e->value;
        } else if (r->kind == RK_WB) {
          for (int k = 0; k < 4; k++) mem[(r->line << 2) + k] = r->data[k];
          auto wit = std::find(wbb.begin(), wbb.end(), r->wbb_entry); if (wit != wbb.end()) wbb.erase(wit);
        }
      } else i++;
    }
  }
  void step_installs() {
    for (size_t i = 0; i < pending_installs.size();) {
      auto pi = pending_installs[i];
      if (pi.due <= t) {
        if (!pi.r->evdelay) {
          int w = choose_way(pi.r->line); CacheLine* ecl = &cache[pi.r->line & 31][w];
          if (ecl->valid && ecl->line != pi.r->line) {
            pi.r->evdelay = true; pending_installs[i].due = pi.due + 1; i++; continue;
          }
        }
        pending_installs.erase(pending_installs.begin() + i);
        DramReq* r = pi.r; MSHR* m = r->mshr;
        int owner = (m && !m->waiters.empty()) ? m->waiters[0]->stream : 0;
        CacheLine* cl = install_line(r->line, pi.data, false, owner);
        if (m) {
          for (auto* it : std::vector<Item*>(m->waiters)) {
            if (it->mode == 1) {
              cl->data[it->word] = (cl->data[it->word] + it->val) & M32; cl->dirty = true; cl->owner = it->stream;
              std::uint32_t nv = it->seq_operand;
              it->result = nv; it->is_upd_result = nv; it->operand_val = nv; it->gather_state = G_DONE; it->gather_done_t = pi.due; it->has_gather_done_t = true;
              gather_remove(it);
            } else complete_gather_item(it, pi.data[it->word], pi.due);
          }
          auto mit = std::find(mshrs.begin(), mshrs.end(), m); if (mit != mshrs.end()) mshrs.erase(mit);
          std::vector<Item*> wl;
          for (auto* it : gather) if (it->gather_state == G_WAIT_LINE && it->line == r->line) wl.push_back(it);
          std::sort(wl.begin(), wl.end(), item_order);
          int k = 0;
          for (auto* it : wl) {
            int dt = pi.due + 6 + 2 * (k++);
            if (it->mode == 1) {
              it->gather_state = G_UPD_PENDING; it->gather_done_t = dt; it->has_gather_done_t = true;
              pending_upd.push_back({dt, it, it->line});
              gather_remove(it);
            } else complete_gather_item(it, pi.data[it->word], dt);
          }
          for (auto* it : std::vector<Item*>(gather)) if (it->gather_state == G_WAIT_MSHR) { it->gather_state = G_NEED; it->lookup_not_before = t + 1; }
        }
      } else i++;
    }
  }

  // execute / retire
  std::uint32_t operand_for_exec(Item* it) {
    if (it->mode == 2) return (std::uint32_t)it->operand;
    return it->operand_val;
  }
  void enqueue_store(int si, int addr, std::uint32_t value) {
    store_pool.push_back(std::make_unique<StoreEntry>()); auto* e = store_pool.back().get();
    e->addr = addr; e->value = value; e->stream = si; e->ready_t = t + 2;
    storebuf[si].push_back(e);
  }
  void step_multiplier_complete() {
    for (int si = 0; si < 2; si++) {
      Item* it = mul_item[si];
      if (!it) continue;
      if (it->has_mul_done_t && it->mul_done_t < t) {
        std::uint32_t prod = (std::uint32_t)(((std::uint64_t)it->val * operand_for_exec(it)) & M32);
        acc[si] = (acc[si] + prod) & M32;
        int done_t = it->mul_done_t; it->has_mul_done_t = false; it->mul_done_t = -1;
        if (it->final) { it->result = acc[si]; it->store_ready_t = done_t + 1; }
        else { it->result = prod; it->exec_done_t = done_t; it->has_exec_done_t = true; mul_item[si] = nullptr; continue; }
      }
      it = mul_item[si];
      if (it && it->final && !it->has_mul_done_t && !it->store_done && t >= it->store_ready_t && it->store_ready_t > 0) {
        if ((int)storebuf[si].size() < 4) {
          enqueue_store(si, it->dst, it->result);
          exec_used_t[si] = t; it->store_done = true; it->exec_done_t = t; it->has_exec_done_t = true; acc[si] = 0; mul_item[si] = nullptr;
        }
      }
    }
  }
  void step_execute() {
    for (int si = 0; si < 2; si++) {
      if (exec_used_t[si] == t) continue;
      while (true) {
        Item* it = nullptr;
        for (auto* x : rob[si]) {
          if (!x->has_exec_done_t && x != mul_item[si]) { it = x; break; }
          if (x == mul_item[si]) { it = nullptr; break; }
        }
        if (!it) break;
        if (it->gather_state != G_DONE || (it->has_gather_done_t && it->gather_done_t > t)) break;
        if (it->empty) {
          if (mul_item[si]) break;
          if ((int)storebuf[si].size() >= 4) break;
          enqueue_store(si, it->dst, 0);
          it->result = 0; it->exec_done_t = t; it->has_exec_done_t = true; acc[si] = 0;
          break;
        }
        if (it->mode == 1) {
          it->result = it->val == 0 ? 0 : it->is_upd_result;
          it->exec_done_t = !it->has_gather_done_t ? t : std::max(it->gather_done_t, t); it->has_exec_done_t = true;
          continue;
        }
        if (it->val == 0 && it->final) {
          if ((int)storebuf[si].size() >= 4) break;
          if (it->store_done) { it->exec_done_t = t; it->has_exec_done_t = true; continue; }
          it->result = acc[si];
          enqueue_store(si, it->dst, acc[si]); it->store_done = true; it->exec_done_t = t; it->has_exec_done_t = true; acc[si] = 0;
          break;
        } else {
          if (mul_item[si]) break;
          int k = mul_cycles(it->val); if (k == 0) k = 1; mul_item[si] = it; mul_busy_until[si] = t + k - 1; it->mul_done_t = t + k - 1; it->has_mul_done_t = true;
          break;
        }
      }
    }
  }
  void step_store_drain() {
    for (int si = 0; si < 2; si++) {
      if (storebuf[si].empty()) continue;
      if ((t % 2) != 0 || t < storebuf[si].front()->ready_t) continue;
      int active = 0; for (auto* r : dram_reqs) if (r->state == RS_PENDING || r->state == RS_COL) active++;
      if (active >= 8) continue;
      StoreEntry* e = storebuf[si].front(); storebuf[si].pop_front();
      int b,rw,c; bankrow_of_addr(e->addr,b,rw,c);
      auto* req = new_req(); req->kind = RK_STORE; req->line = e->addr >> 2; req->addr = e->addr; req->bank=b; req->row=rw; req->col=c; req->client = 2 + si; req->store_entry = e;
      e->req = req; next_store_drain[si] = t + STORE_DRAIN_INTERVAL;
    }
  }
  void step_retire() {
    for (int si = 0; si < 2; si++) {
      if (rob[si].empty()) continue;
      Item* it = rob[si].front();
      if (it->has_exec_done_t && it->exec_done_t < t) {
        rob[si].pop_front(); it->retired = true; it->retire_t = t;
        digest[si] = rotl5(digest[si]) ^ it->result;
        retired_count[si]++;
      }
    }
    int total = retired_count[0] + retired_count[1];
    if (total >= next_boundary) {
      ckpts.push_back({(std::uint32_t)(t - prev_ckpt_t), digest[0], digest[1]});
      prev_ckpt_t = t; next_boundary += 128;
    }
  }

  void run(int max_cycles = 2000000) {
    while (retired_count[0] + retired_count[1] < total_ops && t < max_cycles) {
      t++;
      step_dram_completions();
      step_installs();
      step_pending();
      step_store_drain();
      step_multiplier_complete();
      step_execute();
      step_retire();
      step_gather();
      step_dram();
      step_dispatch();
      step_fetch();
    }
  }
};

} // namespace sim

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
  sim::Sim s;
  s.mem.assign(0x20000, 0);
  for (std::size_t i = 0; i < 0x20000; ++i) s.mem[i] = load_le32(data_.data() + 4 * i);
  auto csr_word = [this](int stream, std::uint32_t word_idx) -> std::uint32_t {
    const auto* arr = stream == 0 ? csr0_.data() : csr1_.data();
    std::size_t sz = stream == 0 ? csr0_.size() : csr1_.size();
    if ((std::size_t)word_idx * 4 + 4 > sz) return 0;
    return load_le32(arr + word_idx * 4);
  };
  std::vector<std::uint32_t> final_mem = s.mem;
  for (int si = 0; si < 2; ++si) {
    std::uint32_t row_base = stream_regs_[si * 3 + 0];
    std::uint32_t num_rows = stream_regs_[si * 3 + 1];
    std::uint32_t ent_base = stream_regs_[si * 3 + 2];
    if (num_rows > 4096) num_rows = 4096;
    for (std::uint32_t r = 0; r < num_rows; ++r) {
      std::uint32_t hb = row_base + r;
      std::uint32_t low = csr_word(si, 2 * hb), high = csr_word(si, 2 * hb + 1);
      int mode = (int)((low >> 17) & 3U);
      int dst = (int)(low & 0x1ffffU);
      std::uint32_t ent_off = high >> 16, nnz = high & 0xffffU;
      if (nnz == 0) {
        sim::Item it; it.stream = si; it.row = (int)r; it.mode = mode; it.dst = dst;
        it.final = true; it.empty = true;
        s.items_storage[si].push_back(it);
      } else {
        for (std::uint32_t k = 0; k < nnz; ++k) {
          if (s.items_storage[si].size() > 200000) break;
          std::uint32_t eidx = ent_base + ent_off + k;
          std::uint32_t elow = csr_word(si, 2 * eidx);
          std::uint32_t eval = csr_word(si, 2 * eidx + 1);
          sim::Item it; it.stream = si; it.row = (int)r; it.mode = mode; it.dst = dst;
          std::uint32_t opraw = elow & 0x1ffffU;
          it.operand = mode == 2 ? ((opraw & 0x10000U) ? (std::int32_t)opraw - 0x20000 : (std::int32_t)opraw)
                                 : (std::int32_t)opraw;
          it.val = eval; it.tag = (int)((elow >> 17) & 0x1fU);
          it.final = (k == nnz - 1); it.empty = false;
          s.items_storage[si].push_back(it);
        }
      }
    }
    for (std::size_t i = 0; i < s.items_storage[si].size(); ++i) {
      auto* it = &s.items_storage[si][i];
      it->idx = (int)i;
      if (it->mode != 2) { it->line = ((it->operand >> 2) & 0x7fff); it->word = it->operand & 3; }
      s.items[si].push_back(it);
    }
    // per-stream sequential functional operands
    std::vector<std::uint32_t> pm = s.mem;
    std::uint32_t acc = 0;
    for (auto* it : s.items[si]) {
      if (it->empty) {
        if (it->mode != 1) pm[it->dst & 0x1ffff] = 0;
        acc = 0; continue;
      }
      if (it->val == 0) {
        if (it->final && it->mode != 1) { pm[it->dst & 0x1ffff] = acc; acc = 0; }
        continue;
      }
      if (it->mode == 1) {
        auto& cell = pm[it->operand & 0x1ffff];
        cell = (cell + it->val) & sim::M32; it->seq_operand = cell;
      } else if (it->mode == 0) {
        it->seq_operand = pm[it->operand & 0x1ffff];
        acc = (acc + (std::uint32_t)(((std::uint64_t)it->val * it->seq_operand) & sim::M32)) & sim::M32;
        if (it->final) { pm[it->dst & 0x1ffff] = acc; acc = 0; }
      } else {
        acc = (acc + (std::uint32_t)(((std::uint64_t)it->val * (std::uint32_t)it->operand) & sim::M32)) & sim::M32;
        if (it->final) { pm[it->dst & 0x1ffff] = acc; acc = 0; }
      }
    }
    for (std::size_t a = 0; a < pm.size(); ++a) if (pm[a] != s.mem[a]) final_mem[a] = pm[a];
  }
  s.total_ops = (int)(s.items[0].size() + s.items[1].size());
  s.run();
  pending_checkpoints_.clear();
  for (auto& c : s.ckpts) pending_checkpoints_.push_back(Checkpoint{c.delta, c.d0, c.d1});
  checkpoint_shadow_ = {};
  digest_ = {s.digest[0], s.digest[1]};
  total_ops_ = (std::uint32_t)s.total_ops;
  cycles = (std::uint32_t)s.t;
  last_cycles_ = cycles;
  for (std::size_t i = 0; i < 0x20000; ++i) store_le32(data_.data() + 4 * i, final_mem[i]);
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
