// Cycle-level model core for the dual-stream sparse vector device.
// Pure C++ (no SystemC); wrapped by device_vp.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>

namespace svcore {

// name, default
#define SVCORE_PARAMS(X) \
  X(fifo_cap, 8) X(rob_cap, 8) X(sb_cap, 4) X(gather_cap, 8) \
  X(cm_ready, 2)      /* dispatch -> earliest execute start for operand-free ops */ \
  X(lookup_lat, 1)    /* dispatch -> earliest cache lookup */ \
  X(hit_ready, 4)     /* lookup -> earliest execute start on a hit */ \
  X(fwd_ready, 2)     /* store data valid -> earliest execute start of a forwarded read */ \
  X(fwd_look, 1) X(emp_fwd, 2) X(fwd_block, 1) X(fwd_early, 0)      /* lookup -> earliest execute start of a forwarded read */ \
  X(miss_dram, 3)     /* lookup -> fill request enters the DRAM request window */ \
  X(fill_ready, 6)    /* fill done -> merged waiter earliest execute start */ \
  X(install_lat, 7)   /* fill done -> line visible to lookups */ \
  X(replay_lat, 7)    /* fill done -> first replay lookup of parked residents */ \
  X(xreplay_lat, 8)   /* same, for residents of the other stream */ \
  X(merge_win, 3) X(hold4, 1) X(last_prio, 1)     /* lookups may merge into an MSHR until this long after its allocation */ \
  X(row_bubble, 0) X(acc_bubble, 1) X(empty_serial, 1)    /* dispatch bubble after a non-empty row's final entry */ \
  X(mshr_retry, 1)    /* MSHR free -> retry lookup of residents waiting for one */ \
  X(replay_cost, 2)   /* server cycles per replayed resident */ \
    X(tRCD, 3) X(tRP, 3) X(tWR, 3) X(tWTR, 2) X(rd_len, 8) X(wr_len, 2) \
  X(win_cap, 8)       /* request window entries */ \
  X(look, 8) X(tFAW, 16) X(wr_arr, 0) X(adm, 1) X(row_own, 1) X(starve, 15) X(tRRD, 0) X(win_hold, 0) X(look_skip, 0)          /* window entries considered by the scheduler */ \
  X(xfer_gap, 2)      /* min cycles between store-buffer drains (per stream) */ \
  X(xfer_lat, 1) X(zf_push, 0) X(store_cache, 1) X(sb_ret_lat, 2)      /* store data valid -> earliest transfer to the window */ \
  X(idle_close, 30)   /* idle cycles before banks are precharged */ \
  X(pf_enable, 1) X(pf_dist, 4) X(debug, 0)

struct Params {
#define X(n, d) int n = d;
  SVCORE_PARAMS(X)
#undef X
  bool set(const char* name, int v) {
#define X(n, d) if (!std::strcmp(name, #n)) { n = v; return true; }
    SVCORE_PARAMS(X)
#undef X
    return false;
  }
};

struct CkptRec { std::uint32_t delta = 0, d0 = 0, d1 = 0; };

class Core {
 public:
  Params P;
  std::vector<std::uint32_t> data;                 // 131072 words
  std::array<std::vector<std::uint64_t>, 2> csr;   // 4096 entries each
  std::array<std::uint32_t, 6> regs{};             // row_base,num_rows,ent_base x2

  std::vector<CkptRec> ckpts;
  std::array<std::uint32_t, 2> digest{};
  std::uint32_t total_ops = 0;
  std::uint64_t total_cycles = 0;
  bool error = false;

  Core() : data(131072, 0) { csr[0].assign(4096, 0); csr[1].assign(4096, 0); }

  void run(std::uint64_t cycle_limit = 2000000);

 private:
  // ---------------- program decode ----------------
  struct Op {
    int mode = 0;            // 0 SPMV 1 UPD 2 CONST_MAC
    bool empty = false, last = false, zero = false, first = false;
    std::uint32_t col = 0, val = 0, dst = 0;
    int tag = 0;
    int L = 1;
    bool gather() const { return !empty && !zero && mode != 2; }
    bool stores() const { return last && mode != 1; }
  };
  std::array<std::vector<Op>, 2> prog;
  void decode(int s);

  // ---------------- per-stream front end ----------------
  struct RobEnt {
    int idx = 0; long base = 0; bool need_sb = false, need_g = false; long sb_ready = 0, g_ready = 0;
    int fwd_from = -1;       // waiting for the data of this (older, same-stream) store op
    long fwd_min = 0;
    long ready() const { return (need_sb || need_g) ? -1 : std::max(base, std::max(sb_ready, g_ready)); }
  };
  struct SbEnt { int idx = 0; std::uint32_t addr = 0, val = 0; long valid_at = -1; long data_at = -1; bool empty = false; };
  struct Stream {
    std::size_t next_offer = 0;
    std::deque<std::pair<int, long>> fifo;   // op idx, accept cycle
    std::deque<RobEnt> rob;                  // popped at execute start
    long unit_free = 0, offer_ok = 0, last_retire = -1;
    int blk_store = -1, blk_op = -1;
    bool retire_pending = false; long retire_at = 0; int retire_idx = 0;
    std::uint32_t retire_result = 0;
    bool push_pending = false; long push_at = 0; int push_idx = 0; std::uint32_t push_val = 0;
    std::uint32_t acc = 0;
    std::deque<SbEnt> sb;                    // store buffer
    std::deque<int> sbwait;                  // row-final ops waiting for a store-buffer slot, in order
    std::vector<long> sballoc, pushat;       // per op: slot allocation cycle, store data cycle
    long last_xfer = -100; std::uint32_t last_xfer_addr = 0; long last_xfer_data = 0;
    std::size_t retired = 0;
  };
  std::array<Stream, 2> st;

  // ---------------- gather service ----------------
  struct GEnt {
    bool valid = false; int s = 0, idx = 0; std::uint32_t line = 0; long seq = 0;
    int state = 0;           // 0 waiting for lookup, 1 merged waiter, 2 parked (line), 3 parked (no MSHR)
    long earliest = 0;       // earliest lookup cycle
    bool replay = false;
    bool want_mshr = false;  // looked up, found no free MSHR, not yet served
  };
  std::array<GEnt, 16> gent{};
  int gather_used = 0;
  std::array<long, 2> server_free{};
  std::array<long, 2> dispatch_ok{};
  void issue_fill(int m, long t);
  void wake_mshr_waiter(long at);
  int free_mshrs() const { int n = 0; for (auto& m : mshr) if (!m.valid) ++n; return n; }
  long gseq = 0;
  void gather_step();
  void gather_free(GEnt& g) { g.valid = false; --gather_used; }

  // ---------------- cache / MSHR ----------------
  struct Line { bool valid = false; std::uint32_t tag = 0; long visible = 0; long lru = 0; bool dirty = false; };
  std::array<std::array<Line, 4>, 32> cache{};
  struct Mshr {
    bool valid = false; std::uint32_t line = 0; long alloc = 0;
    bool held = false;       // request not yet issued (last MSHR, owner not at ROB head)
    bool issued = false; long issue_at = -1;
    int owner_s = 0, owner_idx = 0; int waiters = 0; bool prefetch = false;
  };
  struct Installing { std::uint32_t line; long F; int owner_s; };
  std::vector<Installing> installing;        // fills done, line not yet visible
  std::array<Mshr, 4> mshr{};

  // ---------------- DRAM ----------------
  struct Bank { bool open = false; int row = -1; long rw_ok = 0, act_ok = 0, pre_ok = 0;  bool used = true; };
  std::array<Bank, 4> bank{};
  long bus_free = 0; std::array<long, 4> act_hist{{-100, -100, -100, -100}}; long last_wr_end = -100; long last_activity = 0;
  struct WEnt { int kind; int ref; int bank; int row; long arr; long seq; bool issued; long done; std::uint32_t addr; long data_at; bool reported = false; };
  std::vector<WEnt> win;                     // request window, arrival order
  struct PendFill { int m; long arr; };
  std::deque<PendFill> fillq;                // fill requests on their way to the window
  long wseq = 0;

  long now = 0;
  std::uint32_t retired_total = 0; long last_ckpt = 0;
  // stride tracker (simple)
  struct Train { bool valid = false; std::uint32_t last = 0; long stride = 0; int conf = 0; };
  std::array<Train, 8> train{};

  void set_ready(int s, int idx, long ready);
  bool cache_lookup(std::uint32_t line, long at, bool touch);
  void install(std::uint32_t line, long vis);
  void fill_done(int m, long F);
  void dram_step();
  void stream_step(int s);
  void on_miss_train(int s, int idx, std::uint32_t line, long t);
  static std::uint32_t rotl(std::uint32_t x, unsigned n) { return (x << n) | (x >> (32 - n)); }
};

// ---------------------------------------------------------------------------
inline void Core::decode(int s) {
  prog[s].clear();
  const std::uint32_t row_base = regs[3 * s], num_rows = regs[3 * s + 1], ent_base = regs[3 * s + 2];
  for (std::uint32_t r = 0; r < num_rows; ++r) {
    const std::uint64_t h = csr[s][(row_base + r) & 4095];
    const std::uint32_t lo = std::uint32_t(h), hi = std::uint32_t(h >> 32);
    const int mode = int((lo >> 17) & 3);
    const std::uint32_t dst = lo & 0x1ffff;
    const std::uint32_t nnz = hi & 0xffff, off = hi >> 16;
    if (nnz == 0) {
      Op o; o.mode = mode; o.empty = true; o.last = true; o.first = true; o.dst = dst; o.zero = true;
      prog[s].push_back(o);
      continue;
    }
    for (std::uint32_t k = 0; k < nnz; ++k) {
      const std::uint64_t e = csr[s][(ent_base + off + k) & 4095];
      const std::uint32_t elo = std::uint32_t(e), val = std::uint32_t(e >> 32);
      Op o; o.mode = mode; o.dst = dst; o.col = elo & 0x1ffff; o.tag = int((elo >> 17) & 31);
      o.val = val; o.zero = (val == 0); o.last = (k + 1 == nnz); o.first = (k == 0);
      std::uint32_t mag = (val & 0x80000000U) ? (0U - val) : val;
      o.L = mag >= 0x1000000U ? 4 : mag >= 0x10000U ? 3 : mag >= 0x100U ? 2 : 1;
      prog[s].push_back(o);
    }
  }
}

inline void Core::set_ready(int s, int idx, long ready) {
  for (auto& e : st[s].rob) if (e.idx == idx) {
    e.g_ready = ready; e.need_g = false;
    return;
  }
}

inline bool Core::cache_lookup(std::uint32_t line, long at, bool touch) {
  auto& set = cache[line & 31];
  for (auto& w : set) if (w.valid && w.tag == (line >> 5) && w.visible <= at) { if (touch) w.lru = at; return true; }
  return false;
}

inline void Core::install(std::uint32_t line, long vis) {
  auto& set = cache[line & 31];
  for (auto& w : set) if (w.valid && w.tag == (line >> 5)) { w.visible = std::min(w.visible, vis); return; }
  Line* v = nullptr;
  for (auto& w : set) if (!w.valid) { v = &w; break; }
  if (!v) { v = &set[0]; for (auto& w : set) if (w.lru < v->lru) v = &w; }
  v->valid = true; v->tag = line >> 5; v->visible = vis; v->lru = vis; v->dirty = false;
}

inline void Core::on_miss_train(int s, int idx, std::uint32_t line, long t) {
  if (!P.pf_enable) return;
  const Op& o = prog[s][idx];
  Train& T = train[(o.tag) & 7];
  if (T.valid) {
    const long d = long(line) - long(T.last);
    if (d != 0 && d == T.stride) T.conf++; else { T.stride = d; T.conf = 0; }
    T.last = line;
    if (T.conf >= 1) {
      const long target = long(line) + P.pf_dist * T.stride;
      if (target >= 0 && target < 32768) {
        const std::uint32_t tl = std::uint32_t(target);
        if (!cache_lookup(tl, t + 100000, false)) {
          bool have = false;
          for (auto& M : mshr) if (M.valid && M.line == tl) have = true;
          if (!have) for (int m = 0; m < 4; ++m) if (!mshr[m].valid) {
            mshr[m] = Mshr(); mshr[m].valid = true; mshr[m].line = tl; mshr[m].alloc = t; mshr[m].prefetch = true; mshr[m].waiters = 0;
            mshr[m].owner_s = s; mshr[m].owner_idx = -1;
            issue_fill(m, t);
            break;
          }
        }
      }
    }
  } else { T.valid = true; T.last = line; T.stride = 0; T.conf = 0; }
}

inline void Core::issue_fill(int m, long t) {
  mshr[m].held = false; mshr[m].issued = true; mshr[m].issue_at = t + P.miss_dram;
  fillq.push_back({m, t + P.miss_dram});
}

// The oldest resident parked for lack of an MSHR retries its lookup.
inline void Core::wake_mshr_waiter(long at) {
  GEnt* best = nullptr;
  for (auto& e : gent) if (e.valid && e.state == 3 && (!best || e.seq < best->seq)) best = &e;
  if (best) { best->state = 0; best->replay = true; best->earliest = at; }
}

// Per-stream lookup server: oldest eligible resident of the stream first.
inline void Core::gather_step() {
  const long t = now;
  // lines whose install completed
  for (std::size_t k = 0; k < installing.size();) {
    if (t >= installing[k].F + P.install_lat) installing.erase(installing.begin() + long(k)); else ++k;
  }
  // a held request is released when its owner reaches the ROB head, or another MSHR is free and unclaimed
  for (int m = 0; m < 4; ++m) {
    Mshr& M = mshr[m];
    if (!M.valid || !M.held) continue;
    bool head = !st[M.owner_s].rob.empty() && st[M.owner_s].rob.front().idx == M.owner_idx;
    bool parked = false;
    for (auto& e : gent) if (e.valid && e.want_mshr) parked = true;
    if (head || (free_mshrs() > 0 && !parked)) {
      if (P.debug) std::fprintf(stderr, "t=%ld release held mshr=%d line=%u (%s)\n", t, m, M.line, head ? "head" : "free");
      issue_fill(m, t);
    }
  }
  // per-stream lookup candidates; a row-final entry wins a same-cycle tie between the streams
  std::array<GEnt*, 2> cand{nullptr, nullptr};
  for (int s = 0; s < 2; ++s) {
    if (t < server_free[s]) continue;
    for (auto& e : gent) {
      if (!e.valid || e.s != s || e.state != 0) continue;
      if (e.earliest > t) continue;
      if (!cand[s] || e.seq < cand[s]->seq) cand[s] = &e;
    }
  }
  int first = 0;
  if (P.last_prio && cand[0] && cand[1] && prog[1][cand[1]->idx].last && !prog[0][cand[0]->idx].last) first = 1;
  for (int k = 0; k < 2; ++k) {
    const int s = k == 0 ? first : 1 - first;
    if (!cand[s]) continue;
    GEnt& e = *cand[s];
    const int cost = e.replay ? P.replay_cost : 1;
    server_free[s] = t + cost;
    {
      // store-buffer forwarding: youngest older store of the same stream to the same word
      Stream& S = st[s];
      const std::uint32_t col = prog[s][e.idx].col;
      const SbEnt* hit = nullptr;
      for (auto& b : S.sb) if (b.addr == col && b.idx < e.idx) hit = &b;
      long fdata = -2;
      if (hit) fdata = hit->data_at;
      // an older row-final op that has no store-buffer slot yet also holds the word
      int pend = -1;
      for (int w : S.sbwait) if (w < e.idx && prog[s][w].dst == col) pend = w;
      if (pend >= 0 && (!hit || pend > hit->idx)) { server_free[s] = t + 1; continue; }
      else if (S.last_xfer == t && S.last_xfer_addr == col) fdata = S.last_xfer_data;
      if (hit && hit->empty && P.emp_fwd) {
        // an empty row's zero is forwarded without waiting; the read is ready one cycle after that row retires
        if (P.debug) std::fprintf(stderr, "t=%ld lookup s%d op%d FORWARD(empty) retired=%ld\n", t, e.s, e.idx, hit->valid_at);
        if (hit->valid_at >= 0) set_ready(e.s, e.idx, std::max(t + (long)P.fwd_look, hit->valid_at + 1));
        else if (P.emp_fwd == 2) { S.blk_store = hit->idx; S.blk_op = e.idx; server_free[s] = t + 1; continue; }
        else for (auto& r : S.rob) if (r.idx == e.idx) { r.fwd_from = hit->idx; r.fwd_min = t + P.fwd_look; }
        gather_free(e);
        continue;
      }
      if (fdata != -2 && P.fwd_block && (fdata < 0 || fdata > t + P.fwd_early)) {
        // the matching store has no data yet: the lookup waits at the head of this stream's queue
        server_free[s] = t + 1;
        continue;
      }
      if (fdata != -2) {
        if (P.debug) std::fprintf(stderr, "t=%ld lookup s%d op%d FORWARD data_at=%ld\n", t, e.s, e.idx, fdata);
        if (fdata >= 0) set_ready(e.s, e.idx, std::max(t + (long)P.fwd_look, fdata + P.fwd_ready));
        else for (auto& r : S.rob) if (r.idx == e.idx) r.fwd_from = hit->idx;
        gather_free(e);
        continue;
      }
    }
    if (cache_lookup(e.line, t, true)) {
      set_ready(e.s, e.idx, t + P.hit_ready);
      if (P.debug) std::fprintf(stderr, "t=%ld lookup s%d op%d line=%u HIT ready=%ld%s\n", t, e.s, e.idx, e.line, t + P.hit_ready, e.replay ? " (replay)" : "");
      gather_free(e);
      continue;
    }
    // fill finished, line not yet visible: wait for the install
    bool inst = false;
    for (auto& I : installing) if (I.line == e.line) {
      e.replay = true; e.earliest = I.F + (I.owner_s == e.s ? P.replay_lat : P.xreplay_lat); inst = true;
      if (P.debug) std::fprintf(stderr, "t=%ld lookup s%d op%d line=%u WAIT-INSTALL\n", t, e.s, e.idx, e.line);
    }
    if (inst) continue;
    Mshr* M = nullptr;
    for (auto& m : mshr) if (m.valid && m.line == e.line) M = &m;
    if (M) {
      if (!M->issued || t <= M->alloc + P.merge_win) { M->waiters++; e.state = 1; M->prefetch = false; }
      else e.state = 2;
      e.want_mshr = false;
      if (P.debug) std::fprintf(stderr, "t=%ld lookup s%d op%d line=%u %s\n", t, e.s, e.idx, e.line, e.state == 1 ? "MERGE" : "PARK");
      continue;
    }
    const int nfree = free_mshrs();
    bool older_waiting = false;
    for (auto& o : gent) if (o.valid && o.want_mshr && o.seq < e.seq) older_waiting = true;
    if (nfree == 0 || older_waiting) {
      e.state = 3; e.want_mshr = true;
      if (P.debug) std::fprintf(stderr, "t=%ld lookup s%d op%d line=%u NO-MSHR\n", t, e.s, e.idx, e.line);
      continue;
    }
    int freem = -1;
    for (int m = 0; m < 4; ++m) if (!mshr[m].valid) { freem = m; break; }
    Mshr& N = mshr[freem];
    N = Mshr(); N.valid = true; N.line = e.line; N.alloc = t; N.waiters = 1; N.owner_s = e.s; N.owner_idx = e.idx;
    const bool head = !st[e.s].rob.empty() && st[e.s].rob.front().idx == e.idx;
    if (P.hold4 && freem == 3 && !head) N.held = true; else issue_fill(freem, t);
    e.state = 1; e.want_mshr = false;
    if (nfree > 1) wake_mshr_waiter(t + 1);
    if (P.debug) std::fprintf(stderr, "t=%ld lookup s%d op%d line=%u MISS mshr=%d%s\n", t, e.s, e.idx, e.line, freem, N.held ? " (held)" : "");
    on_miss_train(e.s, e.idx, e.line, t);
  }
}

inline void Core::fill_done(int m, long F) {
  Mshr& M = mshr[m];
  if (P.debug) std::fprintf(stderr, "t=%ld fill line=%u done waiters=%d\n", now, M.line, M.waiters);
  install(M.line, F + P.install_lat);
  installing.push_back({M.line, F, M.owner_s});
  for (auto& e : gent) {
    if (!e.valid || e.line != M.line) continue;
    if (e.state == 1) { set_ready(e.s, e.idx, F + P.fill_ready); gather_free(e); }
    else if (e.state == 2) { e.state = 0; e.replay = true; e.earliest = F + (M.owner_s == e.s ? P.replay_lat : P.xreplay_lat); }
  }
  M.valid = false;
  wake_mshr_waiter(F + P.mshr_retry);
}

inline void Core::dram_step() {
  const long t = now;
  // completions
  for (std::size_t k = 0; k < win.size();) {
    WEnt& w = win[k];
    if (w.issued && t >= w.done && !w.reported) { w.reported = true; if (w.kind == 0) fill_done(w.ref, w.done); }
    if (w.issued && t >= w.done + (w.kind == 0 ? 0 : P.win_hold)) win.erase(win.begin() + long(k));
    else ++k;
  }
  // arrivals: fills
  int admitted = 0;
  while (!fillq.empty() && fillq.front().arr <= t && int(win.size()) < P.win_cap) {
    if ((P.adm & 4) && admitted) break;
    const int m = fillq.front().m; fillq.pop_front();
    const std::uint32_t word = mshr[m].line << 2;
    win.push_back({0, m, int(word >> 15), int((word >> 8) & 127), t, wseq++, false, -1, word, 0});
    ++admitted;
  }
  // arrivals: stores
  for (int s = 0; s < 2; ++s) {
    Stream& S = st[s];
    if ((P.adm & 1) && admitted) break;
    if (!S.sb.empty() && S.sb.front().valid_at >= 0 && t >= S.sb.front().valid_at + P.xfer_lat &&
        t - S.last_xfer >= P.xfer_gap && int(win.size()) < P.win_cap) {
      const SbEnt e = S.sb.front(); S.sb.pop_front(); S.last_xfer = t;
      bool cached = false;
      if (P.store_cache) {
        auto& set = cache[(e.addr >> 2) & 31];
        for (auto& w : set) if (w.valid && w.tag == ((e.addr >> 2) >> 5) && w.visible <= t) { w.dirty = true; cached = true; }
      }
      if (P.debug) std::fprintf(stderr, "t=%ld s%d store op%d addr=%u -> %s\n", t, s, e.idx, e.addr, cached ? "cache" : "window");
      if (!cached) { win.push_back({1, s, int(e.addr >> 15), int((e.addr >> 8) & 127), t, wseq++, false, -1, e.addr, e.data_at}); if (P.adm & 2) ++admitted; }
      S.last_xfer_addr = e.addr; S.last_xfer_data = e.data_at;
    }
  }
  // scheduler: one command per cycle; requests are scanned oldest first and the first legal command is issued.
  // A request that has waited `starve` cycles stops younger requests for its bank from passing it.
  bool any = false;
  std::array<bool, 4> blocked{};
  int considered = 0;
  for (std::size_t k = 0; k < win.size() && considered < P.look; ++k) {
    WEnt& w = win[k];
    if (!(P.look_skip && w.issued)) ++considered;
    if (w.issued) continue;
    any = true;
    if (blocked[w.bank]) continue;
    Bank& B = bank[w.bank];
    bool done = false;
    if (B.open && B.row == w.row) {
      long ok = std::max(B.rw_ok, bus_free);
      if (w.kind == 0) ok = std::max(ok, last_wr_end + P.tWTR); else ok = std::max(ok, std::max(w.data_at, w.arr + P.wr_arr));
      if (t >= ok) {
        w.issued = true; done = true; B.used = true;
        if (w.kind == 0) {
          w.done = t + P.rd_len; bus_free = w.done; B.pre_ok = std::max(B.pre_ok, w.done);
          if (P.debug) std::fprintf(stderr, "t=%ld DRAM RD line=%u bank=%d row=%d\n", t, w.addr >> 2, w.bank, w.row);
        } else {
          w.done = t + P.wr_len; bus_free = w.done; last_wr_end = w.done; B.pre_ok = std::max(B.pre_ok, w.done + P.tWR);
          if (P.debug) std::fprintf(stderr, "t=%ld DRAM WR addr=%u bank=%d row=%d\n", t, w.addr, w.bank, w.row);
        }
        last_activity = w.done;
      }
    } else if (B.open) {
      if (t >= B.pre_ok && t >= B.rw_ok && (B.used || !P.row_own)) {
        done = true; B.open = false; B.act_ok = t + P.tRP; last_activity = std::max(last_activity, t);
        if (P.debug) std::fprintf(stderr, "t=%ld DRAM PRE bank=%d\n", t, w.bank);
      }
    } else {
      if (t >= B.act_ok && t >= act_hist[0] + P.tFAW) {
        done = true; B.open = true; B.used = false; B.row = w.row; B.rw_ok = t + P.tRCD; last_activity = std::max(last_activity, t);
        act_hist[0] = act_hist[1]; act_hist[1] = act_hist[2]; act_hist[2] = act_hist[3]; act_hist[3] = t;
        if (P.debug) std::fprintf(stderr, "t=%ld DRAM ACT bank=%d row=%d\n", t, w.bank, w.row);
      }
    }
    if (done) break;
    if (t - w.arr >= P.starve) blocked[w.bank] = true;
  }
  if (!any && win.empty() && t >= last_activity + P.idle_close && t >= bus_free) {
    for (auto& B : bank) if (B.open && t >= B.pre_ok) { B.open = false; B.act_ok = t + P.tRP; }
  }
}

inline void Core::stream_step(int s) {
  Stream& S = st[s];
  const long t = now;
  // store data becomes valid
  if (S.push_pending && t >= S.push_at) {
    data[prog[s][S.push_idx].dst] = S.push_val;
    S.push_pending = false;
  }
  // retire
  if (S.retire_pending && t >= S.retire_at) {
    const Op& ro = prog[s][S.retire_idx];
    bool ok = true;
    if (ro.stores()) {
      const long al = S.sballoc[S.retire_idx];
      if (al < 0 || t < al + P.sb_ret_lat) ok = false;
      else for (auto& b : S.sb) if (b.idx == S.retire_idx) b.valid_at = t;
    }
    if (ok) {
      digest[s] = rotl(digest[s], 5) ^ S.retire_result;
      ++S.retired; ++retired_total; ++total_ops;
      S.retire_pending = false; S.last_retire = t;
      if (P.debug && ro.stores()) std::fprintf(stderr, "t=%ld s%d op%d retire (store)\n", t, s, S.retire_idx);
    }
  }
  // execute start (ROB head pop)
  for (int rep = 0; rep < 2; ++rep) {
    if (S.retire_pending || t < S.unit_free || S.rob.empty()) break;
    RobEnt& e = S.rob.front();
    if (e.ready() < 0 || e.ready() > t) break;
    const Op& o = prog[s][e.idx];
    const int idx = e.idx;
    if (o.empty && P.empty_serial && S.last_retire == t) break;   // one retirement per cycle
    S.rob.pop_front();
    if (o.first) S.acc = 0;
    if (o.empty) {
      S.last_retire = t;
      // empty row: no unit time; store data valid now, retires now
      if (o.mode != 1) {
        for (auto& b : S.sb) if (b.idx == idx) { b.val = 0; b.valid_at = t; b.data_at = std::min(b.data_at, t); }
        for (auto& r : S.rob) if (r.fwd_from == idx) { r.fwd_from = -1; r.g_ready = std::max(r.fwd_min, t + 1); r.need_g = false; }
        if (S.blk_store == idx) {
          // the lookup that was waiting on this empty row completes now
          for (auto& g : gent) if (g.valid && g.s == s && g.idx == S.blk_op) { set_ready(s, g.idx, t + 1); gather_free(g); }
          server_free[s] = std::max(server_free[s], t + 1);
          S.blk_store = -1;
        }
        data[o.dst] = 0;
      }
      digest[s] = rotl(digest[s], 5) ^ 0U;
      ++S.retired; ++retired_total; ++total_ops;
      if (P.debug) std::fprintf(stderr, "t=%ld s%d op%d empty-row retire\n", t, s, idx);
      continue;                              // next op may start in the same cycle
    }
    std::uint32_t result = 0;
    long ret = t + 1, busy = t + 1;
    if (o.mode == 1) {                       // UPD
      if (!o.zero) { data[o.col] = data[o.col] + o.val; result = data[o.col]; }
    } else {
      std::uint32_t prod = 0;
      if (!o.zero) {
        const std::uint32_t x = (o.mode == 0) ? data[o.col] : ((o.col & 0x10000U) ? (o.col | 0xfffe0000U) : o.col);
        prod = o.val * x;
      }
      S.acc += prod;
      result = o.last ? S.acc : prod;
      if (o.zero) { ret = t + 1; busy = t + 1; if (o.last) { S.push_pending = true; S.push_at = t + P.zf_push; } }
      else { ret = t + o.L + (o.last ? 1 : 0); busy = ret; if (o.last) { S.push_pending = true; S.push_at = t + o.L; } }
      if (o.last) {
        S.push_idx = idx; S.push_val = S.acc;
        S.pushat[idx] = S.push_at;
        for (auto& b : S.sb) if (b.idx == idx) b.data_at = S.push_at;
        for (auto& r : S.rob) if (r.fwd_from == idx) { r.fwd_from = -1; r.g_ready = S.push_at + P.fwd_ready; r.need_g = false; }
      }
    }
    if (P.debug) std::fprintf(stderr, "t=%ld s%d op%d start ret=%ld busy=%ld\n", t, s, idx, ret, busy);
    S.retire_pending = true; S.retire_at = ret; S.retire_idx = idx; S.retire_result = result;
    S.unit_free = busy;
    break;
  }
  // dispatch FIFO -> ROB
  if (!S.fifo.empty() && S.fifo.front().second < t && t >= dispatch_ok[s] && int(S.rob.size()) < P.rob_cap) {
    const int idx = S.fifo.front().first;
    const Op& o = prog[s][idx];
    bool ok = true;
    if (o.gather() && gather_used >= P.gather_cap) ok = false;
    if (ok) {
      S.fifo.pop_front();
      RobEnt e; e.idx = idx; e.base = t + P.cm_ready; e.need_g = o.gather();
      e.need_sb = o.stores() && o.empty;
      if (o.stores()) S.sbwait.push_back(idx);
      if (o.gather()) {
        for (auto& g : gent) if (!g.valid) {
          g = GEnt(); g.valid = true; g.s = s; g.idx = idx; g.line = o.col >> 2; g.seq = gseq++;
          g.earliest = t + P.lookup_lat; ++gather_used; break;
        }
      }
      S.rob.push_back(e);
      if (o.last && !o.empty) dispatch_ok[s] = t + 1 + P.row_bubble;
      if (P.debug) std::fprintf(stderr, "t=%ld s%d op%d dispatch\n", t, s, idx);
    }
  }
  // store-buffer allocation for the oldest row-final op still waiting for a slot
  if (!S.sbwait.empty() && int(S.sb.size()) < P.sb_cap) {
    const int idx = S.sbwait.front(); S.sbwait.pop_front();
    SbEnt b; b.idx = idx; b.addr = prog[s][idx].dst; b.empty = prog[s][idx].empty;
    if (b.empty) b.data_at = t; else if (S.pushat[idx] >= 0) b.data_at = std::max(S.pushat[idx], t);
    S.sb.push_back(b);
    S.sballoc[idx] = t;
    for (auto& e : S.rob) if (e.idx == idx && e.need_sb) { e.need_sb = false; e.sb_ready = t + P.cm_ready; }
  }
  // accept
  if (S.next_offer < prog[s].size() && int(S.fifo.size()) < P.fifo_cap && t >= S.offer_ok) {
    const Op& ao = prog[s][S.next_offer];
    if (ao.last && !ao.empty) S.offer_ok = t + 1 + P.acc_bubble;
    S.fifo.push_back({int(S.next_offer), t}); ++S.next_offer;
  }
}

inline void Core::run(std::uint64_t cycle_limit) {
  decode(0); decode(1);
  ckpts.clear(); digest = {0, 0}; total_ops = 0; total_cycles = 0; error = false;
  st[0] = Stream(); st[1] = Stream();
  for (int s = 0; s < 2; ++s) { st[s].sballoc.assign(prog[s].size(), -1); st[s].pushat.assign(prog[s].size(), -1); }
  for (auto& set : cache) for (auto& w : set) w = Line();
  for (auto& M : mshr) M = Mshr();
  for (auto& g : gent) g = GEnt();
  gather_used = 0; server_free = {0, 0}; dispatch_ok = {0, 0}; gseq = 0; installing.clear();
  win.clear(); fillq.clear(); wseq = 0;
  for (auto& B : bank) B = Bank();
  for (auto& T : train) T = Train();
  bus_free = 0; act_hist = {-100, -100, -100, -100}; last_wr_end = -100; last_activity = 0; now = 0; retired_total = 0; last_ckpt = 0;
  const std::size_t total = prog[0].size() + prog[1].size();
  std::uint32_t emitted = 0;
  while (true) {
    ++now;
    if (std::uint64_t(now) > cycle_limit) { error = true; break; }
    dram_step();
    gather_step();
    stream_step(0);
    stream_step(1);
    if (retired_total / 128 > emitted) {
      CkptRec c; c.delta = std::uint32_t(now - last_ckpt); c.d0 = digest[0]; c.d1 = digest[1];
      ckpts.push_back(c); last_ckpt = now; ++emitted;
    }
    if (st[0].retired + st[1].retired >= total) {
      const bool drained = win.empty() && st[0].sb.empty() && st[1].sb.empty() && fillq.empty();
      if (drained) break;
    }
  }
  total_cycles = std::uint64_t(now);
}

}  // namespace svcore
