#include "device_vp.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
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
std::uint32_t rotl5(std::uint32_t v) { return (v << 5) | (v >> 27); }

// ---------------------------------------------------------------------------
// Cycle model of the dual-stream sparse vector device.
// ---------------------------------------------------------------------------
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

bool g_trace = false;
#define TR(...) do { if (g_trace) { std::fprintf(stderr, __VA_ARGS__); } } while (0)

int envi(const char* name, int dflt) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : dflt;
}

struct Op {
  int mode = 0;       // 0 SPMV, 1 UPD, 2 CONST_MAC
  bool empty = false; // empty-row pseudo op
  bool last = false;  // row-final
  u32 col = 0;        // word address (SPMV/UPD)
  u32 imm = 0;        // sign-extended immediate
  u32 val = 0;
  u32 dst = 0;
  bool zero() const { return empty || val == 0; }
  bool needs_data() const { return !zero() && mode != 2; }
};

int mult_cycles(u32 val) {
  u32 a = (val & 0x80000000U) ? (0U - val) : val;
  if (a >> 24) return 4;
  if (a >> 16) return 3;
  if (a >> 8) return 2;
  return 1;
}

struct Store { u32 addr = 0; u32 value = 0; };

struct DramReq {
  int src = 0;     // 0 fill, 1 writeback, 2 s0 store, 3 s1 store
  int kind = 0;    // 0 store word, 1 line read, 2 line write
  u32 addr = 0;    // word address
  u32 value = 0;
  i64 arrival = 0;
  int id = 0;      // client tag (mshr index)
  bool issued = false;
  i64 done_at = 0;
  int bank() const { return int((addr >> 15) & 3U); }
  int row() const { return int((addr >> 8) & 0x7fU); }
};

struct Bank {
  bool open = false;
  int row = 0;
  i64 act_ok = 0;   // earliest ACT (after PRE)
  i64 rw_ok = 0;    // earliest RD/WR (after ACT)
  i64 pre_ok = 0;   // earliest PRE
  i64 busy_until = 0;
};

struct RobEntry {
  Op op;
  u32 seq = 0;
  bool data_ready = false;
  i64 ready_at = 0;  // cycle from which exec may start
};

struct Stream {
  u32 row_base = 0, num_rows = 0, ent_base = 0;
  u32 row = 0, ent = 0, nnz = 0, ent_off = 0;
  bool hdr = false;
  int hmode = 0; u32 hdst = 0;
  bool offer_valid = false; Op offer;
  std::deque<std::pair<Op, i64>> fifo;  // op, cycle accepted
  std::deque<RobEntry> rob;
  u32 next_seq = 0;
  bool mul_busy = false; i64 mul_done = 0; u32 mul_x = 0;
  bool pend_final = false; u32 pend_result = 0; Store pend_store; bool pend_has_store = false;
  u32 acc = 0;
  std::deque<Store> sb;
  i64 sb_next_pop = 0;
  std::deque<i64> sb_push_time;
  u32 digest = 0; u32 retired = 0;
  bool fetch_done() const { return row >= num_rows && !offer_valid; }
  bool idle() const { return fetch_done() && fifo.empty() && rob.empty() && !pend_final && !mul_busy; }
};

struct GEnt {
  bool valid = false;
  int s = 0; u32 seq = 0;
  u32 col = 0; u32 line = 0; bool upd = false;
  i64 arrive = 0; i64 next_try = 0; u64 order = 0;
  int state = 0;   // 0 waiting for lookup, 1 MSHR waiter, 2 hit, response pending
  i64 resp_at = 0;
};

struct Waiter { int s; u32 seq; int g; };

struct Mshr {
  bool valid = false; u32 line = 0;
  bool sent = false; i64 send_at = 0;
  bool done = false; i64 done_at = 0;
  std::vector<Waiter> w; std::size_t delivered = 0;
  bool installed = false;
};

struct CLine { bool valid = false; u32 line = 0; u64 used = 0; bool dirty = false; };

class Core {
 public:
  std::vector<u32> mem;                 // 131072 words
  std::vector<u64> csr[2];              // 4096 entries each
  Stream st[2];
  std::vector<DramReq> win;
  Bank bank[4];
  GEnt gs[8];
  Mshr ms[4];
  CLine cache[32][4];
  u64 use_ctr = 0, order_ctr = 0;
  bool hit_any = false; u32 hit_line = 0;
  int rr = 0;
  i64 cmd_busy = 0, col_busy = 0;
  i64 cyc = 0;
  u32 total = 0;
  i64 last_ckpt = 0;
  struct Ck { u32 delta, d0, d1; };
  std::vector<Ck> ckpts;
  // parameters
  int tRCD = 3, tRP = 3, tWR = 3, WRDUR = 2, RDDUR = 8, AGE_TH = 15, WIN = 8;
  int SB_DELAY = 3, PREFIRST = 0, RGAP = 4, YOUNG = 1;
  int RETRY = 8, HITLAT = 3, FILLLAT = 4, DELIV = 4, RESV = 1, MAXW = 4, HEADLAT = 0;

  Core() : mem(131072, 0) { csr[0].assign(4096, 0); csr[1].assign(4096, 0); }

  void load_params() {
    tRCD = envi("P_TRCD", tRCD); tRP = envi("P_TRP", tRP); tWR = envi("P_TWR", tWR);
    AGE_TH = envi("P_AGE", AGE_TH); PREFIRST = envi("P_PREFIRST", PREFIRST); SB_DELAY = envi("P_SBD", SB_DELAY);
    RGAP = envi("P_RGAP", RGAP); YOUNG = envi("P_YOUNG", YOUNG);
    RETRY = envi("P_RETRY", RETRY); HITLAT = envi("P_HITLAT", HITLAT); FILLLAT = envi("P_FILLLAT", FILLLAT);
    DELIV = envi("P_DELIV", DELIV); RESV = envi("P_RESV", RESV); MAXW = envi("P_MAXW", MAXW);
    g_trace = envi("P_TRACE", 0) != 0;
  }

  // ---------------- requester ----------------
  void requester(int s) {
    Stream& S = st[s];
    if (!S.offer_valid && S.row < S.num_rows) {
      if (!S.hdr) {
        const u64 h = csr[s][(S.row_base + S.row) & 4095U];
        const u32 lo = u32(h), hi = u32(h >> 32);
        S.hmode = int((lo >> 17) & 3U); S.hdst = lo & 0x1ffffU;
        S.nnz = hi & 0xffffU; S.ent_off = hi >> 16; S.ent = 0;
        if (S.nnz == 0) {
          Op o; o.mode = S.hmode; o.empty = true; o.last = true; o.dst = S.hdst;
          S.offer = o; S.offer_valid = true; S.row++;
        } else {
          S.hdr = true;
        }
      } else {
        const u64 e = csr[s][(S.ent_base + S.ent_off + S.ent) & 4095U];
        const u32 lo = u32(e), hi = u32(e >> 32);
        Op o; o.mode = S.hmode; o.dst = S.hdst; o.val = hi;
        o.col = lo & 0x1ffffU;
        o.imm = (lo & 0x10000U) ? (lo | 0xfffe0000U) : (lo & 0x1ffffU);
        S.ent++;
        o.last = (S.ent == S.nnz);
        if (o.last) { S.hdr = false; S.row++; }
        S.offer = o; S.offer_valid = true;
      }
    }
    if (S.offer_valid && S.fifo.size() < 8) {
      S.fifo.emplace_back(S.offer, cyc);
      S.offer_valid = false;
    }
  }

  // ---------------- dispatch ----------------
  int gfree() const { int n = 0; for (const GEnt& g : gs) if (!g.valid) ++n; return n; }

  void dispatch(int s) {
    Stream& S = st[s];
    if (S.fifo.empty()) return;
    if (S.fifo.front().second >= cyc) return;  // accepted this cycle
    if (S.rob.size() >= 8) return;
    RobEntry r; r.op = S.fifo.front().first; r.seq = S.next_seq;
    r.ready_at = cyc + 1;
    r.data_ready = true;
    if (r.op.needs_data()) {
      int slot = -1;
      for (int i = 0; i < 8; ++i) if (!gs[i].valid) { slot = i; break; }
      if (slot < 0) return;
      GEnt& g = gs[slot];
      g = GEnt(); g.valid = true; g.s = s; g.seq = r.seq; g.col = r.op.col; g.line = r.op.col >> 2;
      g.upd = (r.op.mode == 1); g.arrive = cyc; g.next_try = cyc + 1; g.order = order_ctr++;
      r.data_ready = false;
    }
    S.next_seq++;
    S.fifo.pop_front();
    S.rob.push_back(r);
  }

  RobEntry* find_rob(int s, u32 seq) {
    for (RobEntry& r : st[s].rob) if (r.seq == seq) return &r;
    return nullptr;
  }

  // ---------------- cache ----------------
  CLine* cache_find(u32 line) {
    for (CLine& c : cache[line & 31U]) if (c.valid && c.line == line) return &c;
    return nullptr;
  }
  void cache_install(u32 line) {
    CLine* set = cache[line & 31U];
    CLine* v = nullptr;
    for (int i = 0; i < 4; ++i) if (!set[i].valid) { v = &set[i]; break; }
    if (!v) { v = &set[0]; for (int i = 1; i < 4; ++i) if (set[i].used < v->used) v = &set[i]; }
    v->valid = true; v->line = line; v->used = ++use_ctr; v->dirty = false;
  }

  // ---------------- gather ----------------
  bool lookup(int gi) {
    GEnt& e = gs[gi];
    if (CLine* c = cache_find(e.line)) {
      c->used = ++use_ctr;
      hit_line = e.line; hit_any = true;
      e.state = 2; e.resp_at = cyc + HITLAT;
      RobEntry* r = find_rob(e.s, e.seq);
      r->data_ready = true; r->ready_at = cyc + HITLAT;
      TR("[%lld] gather hit s%d seq%u line=%x\n", (long long)cyc, e.s, e.seq, e.line);
      return true;
    }
    for (int m = 0; m < 4; ++m) {
      Mshr& M = ms[m];
      if (M.valid && M.line == e.line) {
        if (int(M.w.size()) < MAXW && M.delivered == 0) {
          M.w.push_back(Waiter{e.s, e.seq, gi}); e.state = 1;
          TR("[%lld] gather merge s%d seq%u line=%x mshr=%d\n", (long long)cyc, e.s, e.seq, e.line, m);
          return true;
        }
        e.next_try = cyc + RETRY;
        TR("[%lld] gather reject(full) s%d seq%u line=%x\n", (long long)cyc, e.s, e.seq, e.line);
        return false;
      }
    }
    int nfree = 0, first = -1;
    for (int m = 0; m < 4; ++m) if (!ms[m].valid) { ++nfree; if (first < 0) first = m; }
    const bool head = !st[e.s].rob.empty() && st[e.s].rob.front().seq == e.seq;
    if (nfree >= 2 || (nfree >= 1 && (head || !RESV))) {
      Mshr& M = ms[first];
      M = Mshr(); M.valid = true; M.line = e.line; M.send_at = cyc + FILLLAT;
      M.w.push_back(Waiter{e.s, e.seq, gi}); e.state = 1;
      TR("[%lld] gather alloc s%d seq%u line=%x mshr=%d\n", (long long)cyc, e.s, e.seq, e.line, first);
      return true;
    }
    e.next_try = cyc + RETRY;
    TR("[%lld] gather reject(mshr) s%d seq%u line=%x\n", (long long)cyc, e.s, e.seq, e.line);
    return false;
  }

  void gather() {
    // release slots of answered hits
    for (GEnt& g : gs) if (g.valid && g.state == 2 && g.resp_at <= cyc) g.valid = false;
    // lookups: candidates in arrival order
    bool granted = false;
    hit_any = false;
    bool tried[8] = {false, false, false, false, false, false, false, false};
    for (;;) {
      int pick = -1;
      for (int i = 0; i < 8; ++i) {
        const GEnt& g = gs[i];
        if (!g.valid || g.state != 0 || tried[i] || g.next_try > cyc) continue;
        if (pick < 0 || g.order < gs[pick].order) pick = i;
      }
      if (pick < 0) break;
      tried[pick] = true;
      if (lookup(pick)) {
        granted = true;
        // cross-stream coalescing on the same line
        const int os = 1 - gs[pick].s;
        int o = -1;
        for (int i = 0; i < 8; ++i) {
          const GEnt& g = gs[i];
          if (!g.valid || g.state != 0 || tried[i] || g.next_try > cyc || g.s != os || g.line != gs[pick].line) continue;
          if (o < 0 || g.order < gs[o].order) o = i;
        }
        if (o >= 0) { tried[o] = true; lookup(o); }
        break;
      }
    }
    // MSHR fill requests
    for (int m = 0; m < 4; ++m) {
      Mshr& M = ms[m];
      if (M.valid && !M.sent && cyc >= M.send_at && int(win.size()) < WIN) {
        DramReq q; q.src = 0; q.kind = 1; q.addr = M.line << 2; q.arrival = cyc; q.id = m;
        win.push_back(q); M.sent = true;
        TR("[%lld] fill req line=%x mshr=%d\n", (long long)cyc, M.line, m);
      }
    }
    // MSHR deliveries (one per cycle, only when no lookup was granted)
    (void)granted;
    {
      int best = -1;
      for (int m = 0; m < 4; ++m) {
        const Mshr& M = ms[m];
        if (hit_any && M.valid && M.line == hit_line) continue;
        if (M.valid && M.done && cyc >= M.done_at + DELIV && M.delivered < M.w.size())
          if (best < 0 || M.done_at < ms[best].done_at) best = m;
      }
      if (best >= 0) {
        Mshr& M = ms[best];
        const Waiter& w = M.w[M.delivered++];
        RobEntry* r = find_rob(w.s, w.seq);
        r->data_ready = true; r->ready_at = cyc;
        gs[w.g].valid = false;
        if (!M.installed) { cache_install(M.line); M.installed = true; }
        TR("[%lld] mshr %d deliver s%d seq%u\n", (long long)cyc, best, w.s, w.seq);
        if (M.delivered == M.w.size()) M.valid = false;
      }
    }
  }

  // ---------------- execute / retire ----------------
  void count_retire(int s, u32 result) {
    Stream& S = st[s];
    S.digest = rotl5(S.digest) ^ result;
    S.retired++;
    total++;
    TR("[%lld] s%d retire #%u result=%08x\n", (long long)cyc, s, S.retired, result);
  }

  u32 read_word(int s, u32 addr) {
    // own-stream pending stores first (youngest first), then memory
    Stream& S = st[s];
    if (S.pend_final && S.pend_has_store && S.pend_store.addr == addr) return S.pend_store.value;
    for (auto it = S.sb.rbegin(); it != S.sb.rend(); ++it) if (it->addr == addr) return it->value;
    for (auto it = win.rbegin(); it != win.rend(); ++it)
      if (it->kind == 0 && it->src == 2 + s && it->addr == addr) return it->value;
    return mem[addr];
  }

  void complete_op(int s, const RobEntry& r, u32 x) {
    Stream& S = st[s];
    const Op& o = r.op;
    u32 result = 0;
    bool store = false;
    Store stv;
    if (o.mode == 1) {
      result = o.zero() ? 0U : (x + o.val);
      if (!o.zero()) mem[o.col] = result;
    } else {
      u32 prod = 0;
      if (!o.zero()) prod = o.val * (o.mode == 2 ? o.imm : x);
      S.acc += prod;
      result = prod;
      if (o.last) {
        result = o.empty ? 0U : S.acc;
        store = true; stv.addr = o.dst; stv.value = result;
        S.acc = 0;
      }
    }
    if (o.last && o.mode != 1) {
      S.pend_final = true; S.pend_result = result; S.pend_has_store = store; S.pend_store = stv;
    } else {
      count_retire(s, result);
    }
  }

  void exec(int s) {
    Stream& S = st[s];
    bool retired = false;   // a retire already happened in this cycle
    if (S.pend_final) {
      if (!S.pend_has_store || S.sb.size() < 4) {
        if (S.pend_has_store) { S.sb.push_back(S.pend_store); S.sb_push_time.push_back(cyc); }
        count_retire(s, S.pend_result);
        S.pend_final = false;
        retired = true;
      }
    }
    if (S.mul_busy) {
      if (cyc < S.mul_done) return;
      const bool fin0 = S.rob.front().op.last && S.rob.front().op.mode != 1;
      if (fin0 ? S.pend_final : retired) return;  // stall
      S.mul_busy = false;
      RobEntry r = S.rob.front(); S.rob.pop_front();
      complete_op(s, r, S.mul_x);
      if (!fin0) retired = true;
    }
    if (S.rob.empty()) return;
    RobEntry& h = S.rob.front();
    if (!h.data_ready || cyc < h.ready_at) return;
    if (S.pend_final) return;   // previous (final) op has not retired yet
    if (h.op.zero()) {
      const bool fin = h.op.last && h.op.mode != 1;
      if (!fin && retired) return;
      RobEntry r = h; S.rob.pop_front();
      complete_op(s, r, 0);
      if (fin || S.rob.empty()) return;
      // a multiply behind a retiring zero may start in the same cycle
      RobEntry& n = S.rob.front();
      if (n.op.zero() || !n.data_ready || cyc < n.ready_at) return;
      S.mul_busy = true;
      S.mul_x = n.op.needs_data() ? read_word(s, n.op.col) : 0U;
      S.mul_done = cyc + (n.op.mode == 1 ? 1 : mult_cycles(n.op.val));
    } else {
      S.mul_busy = true;
      S.mul_x = h.op.needs_data() ? read_word(s, h.op.col) : 0U;
      S.mul_done = cyc + (h.op.mode == 1 ? 1 : mult_cycles(h.op.val));
    }
  }

  // ---------------- store client ----------------
  void store_client(int s) {
    Stream& S = st[s];
    if (S.sb.empty()) return;
    if (cyc < S.sb_push_time.front() + SB_DELAY) return;
    if (cyc < S.sb_next_pop) return;
    if (int(win.size()) >= WIN) return;
    DramReq q; q.src = 2 + s; q.kind = 0; q.addr = S.sb.front().addr; q.value = S.sb.front().value;
    q.arrival = cyc;
    win.push_back(q);
    TR("[%lld] s%d store -> window addr=%05x (win=%zu)\n", (long long)cyc, s, q.addr, win.size());
    S.sb.pop_front(); S.sb_push_time.pop_front();
    S.sb_next_pop = cyc + 2;
  }

  // ---------------- DRAM ----------------
  void dram_complete() {
    for (std::size_t i = 0; i < win.size();) {
      if (win[i].issued && win[i].done_at <= cyc) {
        DramReq& q = win[i];
        if (q.kind == 0) mem[q.addr] = q.value;
        if (q.kind == 1) { ms[q.id].done = true; ms[q.id].done_at = cyc; }
        TR("[%lld] dram done src=%d addr=%05x\n", (long long)cyc, q.src, q.addr);
        win.erase(win.begin() + i);
      } else {
        ++i;
      }
    }
  }

  int ob[4]; bool fb[4];
  void bank_state() {
    for (int b = 0; b < 4; ++b) { ob[b] = -1; fb[b] = false; }
    for (std::size_t i = 0; i < win.size(); ++i) {
      const DramReq& q = win[i];
      if (q.issued) continue;
      const int b = q.bank();
      if (ob[b] < 0) { ob[b] = int(i); fb[b] = (cyc - q.arrival) >= AGE_TH; }
    }
  }

  bool dram_column() {
    if (cyc < cmd_busy || cyc < col_busy) return false;
    for (std::size_t i = 0; i < win.size(); ++i) {
      DramReq& q = win[i];
      if (q.issued) { if (YOUNG) break; continue; }
      const int bi = q.bank();
      if (fb[bi] && int(i) != ob[bi]) continue;
      Bank& b = bank[bi];
      if (b.open && b.row == q.row() && cyc >= b.rw_ok && cyc >= b.busy_until) {
        const int dur = (q.kind == 0) ? WRDUR : RDDUR;
        q.issued = true; q.done_at = cyc + dur;
        col_busy = cyc + ((q.kind == 0) ? WRDUR : (YOUNG ? RGAP : RDDUR));
        cmd_busy = cyc + 1;
        b.pre_ok = cyc + dur + (q.kind == 1 ? 0 : tWR);
        b.busy_until = cyc + dur;
        TR("[%lld] dram RW src=%d addr=%05x fin@%lld\n", (long long)cyc, q.src, q.addr, (long long)q.done_at);
        return true;
      }
    }
    return false;
  }

  bool dram_row_pass(int which) {  // which: 0 any, 1 PRE only, 2 ACT only
    bool touched[4] = {false, false, false, false};
    for (std::size_t i = 0; i < win.size(); ++i) {
      DramReq& q = win[i];
      if (q.issued) continue;
      const int bi = q.bank();
      if (touched[bi]) continue;
      touched[bi] = true;
      Bank& b = bank[bi];
      if (!b.open) {
        if (which != 1 && cyc >= b.act_ok) {
          b.open = true; b.row = q.row(); b.rw_ok = cyc + tRCD;
          cmd_busy = cyc + 1;
          TR("[%lld] dram ACT bank=%d row=%d\n", (long long)cyc, bi, b.row);
          return true;
        }
      } else if (b.row != q.row()) {
        if (which == 2) continue;
        bool hit_pending = false;
        for (std::size_t j = 0; j < win.size(); ++j) {
          const DramReq& o = win[j];
          if (!o.issued && o.bank() == bi && o.row() == b.row) { hit_pending = true; break; }
        }
        const bool allow = !hit_pending || fb[bi];
        if (allow && cyc >= b.pre_ok && cyc >= b.busy_until) {
          b.open = false; b.act_ok = cyc + tRP;
          cmd_busy = cyc + 1;
          TR("[%lld] dram PRE bank=%d\n", (long long)cyc, bi);
          return true;
        }
      }
    }
    return false;
  }

  bool dram_row() {
    if (cyc < cmd_busy) return false;
    if (PREFIRST == 1) { if (dram_row_pass(1)) return true; return dram_row_pass(2); }
    if (PREFIRST == 2) { if (dram_row_pass(2)) return true; return dram_row_pass(1); }
    return dram_row_pass(0);
  }

  void dram() {
    bank_state();
    if (dram_column()) return;
    dram_row();
  }

  bool all_done() const {
    for (const GEnt& g : gs) if (g.valid) return false;
    for (const Mshr& m : ms) if (m.valid) return false;
    return st[0].idle() && st[1].idle() && st[0].sb.empty() && st[1].sb.empty() && win.empty();
  }

  u32 run(u32 regs[6], i64 limit) {
    load_params();
    for (int s = 0; s < 2; ++s) {
      st[s] = Stream();
      st[s].row_base = regs[3 * s]; st[s].num_rows = regs[3 * s + 1]; st[s].ent_base = regs[3 * s + 2];
    }
    win.clear();
    for (auto& b : bank) b = Bank();
    for (auto& g : gs) g = GEnt();
    for (auto& m : ms) m = Mshr();
    for (auto& set : cache) for (auto& c : set) c = CLine();
    use_ctr = 0; order_ctr = 0; rr = 0;
    cmd_busy = 0; col_busy = 0; cyc = 0; total = 0; last_ckpt = 0; ckpts.clear();
    while (cyc < limit) {
      ++cyc;
      const u32 before = total;
      dram_complete();
      gather();
      for (int s = 0; s < 2; ++s) store_client(s);
      dram();
      for (int s = 0; s < 2; ++s) exec(s);
      for (int s = 0; s < 2; ++s) dispatch(s);
      for (int s = 0; s < 2; ++s) requester(s);
      if (total / 128U != before / 128U) {
        ckpts.push_back(Ck{u32(cyc - last_ckpt), st[0].digest, st[1].digest});
        last_ckpt = cyc;
      }
      if (all_done()) break;
    }
    return u32(cyc);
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
  pending_checkpoints_.clear();
  checkpoint_shadow_ = {};
  total_ops_ = 0;
  digest_ = {};
  Core core;
  for (std::size_t i = 0; i < 131072U; ++i) core.mem[i] = load_le32(data_.data() + 4U * i);
  for (std::size_t i = 0; i < 4096U; ++i) {
    core.csr[0][i] = std::uint64_t(load_le32(csr0_.data() + 8U * i)) |
                     (std::uint64_t(load_le32(csr0_.data() + 8U * i + 4U)) << 32);
    core.csr[1][i] = std::uint64_t(load_le32(csr1_.data() + 8U * i)) |
                     (std::uint64_t(load_le32(csr1_.data() + 8U * i + 4U)) << 32);
  }
  std::uint32_t regs[6];
  for (int i = 0; i < 6; ++i) regs[i] = stream_regs_[std::size_t(i)];
  cycles = core.run(regs, 2000000);
  for (std::size_t i = 0; i < 131072U; ++i) store_le32(data_.data() + 4U * i, core.mem[i]);
  for (const auto& c : core.ckpts) {
    if (pending_checkpoints_.size() < 128U) {
      Checkpoint k; k.delta = c.delta; k.digest0 = c.d0; k.digest1 = c.d1;
      pending_checkpoints_.push_back(k);
    }
  }
  digest_[0] = core.st[0].digest;
  digest_[1] = core.st[1].digest;
  total_ops_ = core.total;
  last_cycles_ = cycles;
  status_ &= ~1U;
  status_ |= 2U;
  if (!core.all_done()) status_ |= 4U;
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
