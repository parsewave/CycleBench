#include "device_vp.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace {

constexpr std::uint32_t kSimCycleLimit = 2000000U;
constexpr std::size_t kSimMaxCheckpoints = 128U;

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

std::uint32_t rotl32(std::uint32_t x, unsigned k) {
  return (x << k) | (x >> (32U - k));
}

std::uint32_t mul_cycles(std::uint32_t val) {
  const std::int32_t sval = static_cast<std::int32_t>(val);
  const std::uint32_t mag = (sval < 0) ? (0U - val) : val;
  if (mag <= 0xFFU) return 1U;
  if (mag <= 0xFFFFU) return 2U;
  if (mag <= 0xFFFFFFU) return 3U;
  return 4U;
}

std::int32_t sign_extend_17(std::uint32_t raw) {
  raw &= 0x1FFFFU;
  if (raw & 0x10000U) return static_cast<std::int32_t>(raw | 0xFFFE0000U);
  return static_cast<std::int32_t>(raw);
}

struct Uop {
  std::uint8_t mode = 0;        // 0=SPMV, 1=UPD, 2=CONST_MAC
  bool is_empty = false;
  bool is_last = false;
  std::uint8_t row_tag = 0;
  std::uint32_t dst_addr = 0;
  std::uint32_t col_or_imm = 0; // raw 17-bit
  std::uint32_t val = 0;
};

struct RobEntry {
  bool valid = false;
  bool ready = false;
  std::uint32_t ready_cycle = 0;
  bool in_exec = false;
  std::uint32_t rem_cycles = 0;
  Uop uop{};
  std::uint32_t mem_word = 0;
};

struct StoreBufEntry {
  std::uint32_t addr = 0;
  std::uint32_t data = 0;
  std::uint32_t enqueue_cycle = 0;
  bool sent_to_dram = false;
  std::uint32_t free_cycle = 0;
};

struct StreamState {
  // Config
  std::uint32_t row_base = 0;
  std::uint32_t num_rows = 0;
  std::uint32_t ent_base = 0;

  // CSR Fetcher
  std::uint32_t row_idx = 0;
  bool in_row = false;
  std::uint8_t cur_mode = 0;
  std::uint32_t cur_dst = 0;
  std::uint32_t ent_cursor = 0;
  std::uint32_t rem_nnz = 0;
  bool fetch_done = false;

  // 8-entry CSR FIFO
  std::deque<Uop> csr_fifo;

  // 8-entry in-order gather ROB (head executes in-place and frees on retirement)
  std::array<RobEntry, 8> rob{};
  std::uint8_t rob_head = 0;
  std::uint8_t rob_tail = 0;
  std::uint8_t rob_count = 0;

  // Row accumulator
  std::uint32_t acc = 0;

  // 4-entry store buffer
  std::deque<StoreBufEntry> store_buf;
  std::uint32_t sb_next_drain_cycle = 0;

  // Stats
  std::uint32_t digest = 0;
  std::uint32_t retired = 0;
  bool error = false;
};

struct GatherEntry {
  bool valid = false;
  std::uint8_t stream = 0;
  std::uint8_t rob_id = 0;
  std::uint8_t mode = 0; // 0=SPMV, 1=UPD
  std::uint8_t row_tag = 0;
  std::uint32_t addr = 0;
  std::uint32_t val = 0;
  std::uint64_t arrival_seq = 0;
  std::uint32_t age = 0;
};

struct CacheLine {
  bool valid = false;
  bool dirty = false;
  bool prefetched = false;
  std::uint8_t owner = 0;
  std::uint32_t line_addr = 0;
  std::array<std::uint32_t, 4> words{};
};

struct CacheSet {
  std::array<CacheLine, 4> ways{};
  std::uint8_t root = 0;
  std::uint8_t left = 0;
  std::uint8_t right = 0;

  void touch(int w) {
    if (w == 0) { root = 1; left = 1; }
    else if (w == 1) { root = 1; left = 0; }
    else if (w == 2) { root = 0; right = 1; }
    else { root = 0; right = 0; }
  }

  int victim() const {
    for (int i = 0; i < 4; ++i) {
      if (!ways[i].valid) return i;
    }
    if (root == 0) return (left == 0) ? 0 : 1;
    return (right == 0) ? 2 : 3;
  }
};

struct MshrWaiter {
  std::uint8_t stream = 0;
  std::uint8_t rob_id = 0;
  std::uint8_t mode = 0;
  std::uint32_t addr = 0;
  std::uint32_t val = 0;
};

struct MshrEntry {
  bool valid = false;
  bool is_prefetch = false;
  bool dram_done = false;
  bool evict_stalled = false;
  bool installed = false;
  std::uint8_t owner = 0;
  std::uint32_t line_addr = 0;
  std::uint32_t beats_sent = 0;
  std::uint32_t beats_done = 0;
  std::uint32_t inst_cycle = 0;
  std::deque<std::pair<std::uint32_t, std::uint32_t>> ret_pipe; // (ready_cycle, beat_idx)
  std::array<std::uint32_t, 4> words{};
  std::vector<MshrWaiter> waiters;
  std::size_t drain_idx = 0;
};

struct WbbEntry {
  std::uint32_t line_addr = 0;
  std::array<std::uint32_t, 4> words{};
  bool draining = false;
  std::uint32_t beats_sent = 0;
  std::uint32_t beats_done = 0;
};

struct StrideRow {
  bool valid = false;
  std::uint8_t tag_key = 0;
  std::uint32_t last_line = 0;
  std::int32_t stride = 0;
  std::uint8_t conf = 0;
  std::uint64_t lru_seq = 0;
};

struct PfReservation {
  bool valid = false;
  std::uint32_t line_addr = 0;
  std::uint8_t owner = 0;
};

enum class DramKind : std::uint8_t {
  MISS_BEAT = 0,
  WB_BEAT = 1,
  STORE_S0 = 2,
  STORE_S1 = 3,
};

struct DramBeat {
  bool valid = false;
  DramKind kind = DramKind::MISS_BEAT;
  std::uint32_t addr = 0;
  std::uint32_t bank = 0;
  std::uint32_t row = 0;
  std::uint32_t mshr_idx = 0;
  std::uint32_t beat_idx = 0;
  std::uint32_t write_data = 0;
  std::uint32_t enqueue_cycle = 0;
  std::uint32_t age = 0;
};

struct InflightWrite {
  std::uint32_t done_cycle = 0;
  DramKind kind = DramKind::STORE_S0;
  std::uint32_t addr = 0;
  std::uint32_t data = 0;
};

struct DramBank {
  bool row_open = false;
  std::uint32_t open_row = 0;
  bool precharging = false;
  std::uint32_t pre_done_cycle = 0;
  std::int32_t pre_target_row = -1;
  bool activating = false;
  std::uint32_t act_start_cycle = 0;
  std::uint32_t act_done_cycle = 0;
  std::uint32_t act_row = 0;
  std::uint32_t busy_until = 0;       // cannot start PRE/ACT/CAS before this
  std::uint32_t pre_ready_until = 0;  // tRAS / tWR guard for PRE
  std::uint32_t idle_cycles = 0;
  std::uint32_t row_hits = 0;
};

struct CoreSim {
  std::array<std::uint8_t, 0x80000>& mem;
  const std::array<std::uint8_t, 0x8000>& csr0;
  const std::array<std::uint8_t, 0x8000>& csr1;

  std::array<StreamState, 2> st{};
  std::array<GatherEntry, 8> gather{};
  std::uint64_t gather_seq = 0;
  bool has_recent_line = false;
  std::uint32_t recent_line = 0;
  std::array<std::uint32_t, 2> starve{};
  std::uint8_t admit_rr = 0;
  std::uint8_t grant_rr = 0;

  std::array<CacheSet, 32> cache{};
  std::deque<CacheLine> vb;
  std::deque<WbbEntry> wbb;
  std::array<MshrEntry, 4> mshr{};
  std::uint32_t cache_port_busy_until = 0;

  std::array<StrideRow, 8> stride_tbl{};
  std::array<bool, 32> set_marks{};
  std::array<PfReservation, 4> pf_res{};
  std::uint8_t pf_debt = 0;
  std::uint64_t stride_seq = 0;

  std::array<DramBank, 4> banks{};
  std::deque<DramBeat> dram_q;
  DramBeat pending_beat{};
  std::deque<InflightWrite> inflight_wr;
  std::uint32_t data_bus_busy_until = 0;
  bool last_was_write = false;
  std::uint32_t last_wr_cycle = 0;
  std::uint32_t last_rd_cycle = 0;
  std::uint32_t ref_timer = 0;
  std::uint32_t ref_debt = 0;
  std::uint32_t ref_debt_age = 0;
  bool refreshing = false;
  std::uint32_t ref_done_cycle = 0;

  std::uint32_t total_ops = 0;
  std::uint32_t next_ckpt_target = 128;
  std::uint32_t last_ckpt_cycle = 0;
  std::deque<std::array<std::uint32_t, 3>> ckpts;
  bool error = false;

  CoreSim(std::array<std::uint8_t, 0x80000>& m,
          const std::array<std::uint8_t, 0x8000>& c0,
          const std::array<std::uint8_t, 0x8000>& c1)
      : mem(m), csr0(c0), csr1(c1) {}

  std::uint32_t mem_read_word(std::uint32_t word_addr) const {
    return load_le32(mem.data() + (word_addr & 0x1FFFFU) * 4U);
  }
  void mem_write_word(std::uint32_t word_addr, std::uint32_t val) {
    store_le32(mem.data() + (word_addr & 0x1FFFFU) * 4U, val);
  }
  void mem_write_line(std::uint32_t line_addr, const std::array<std::uint32_t, 4>& w) {
    const std::uint32_t base = (line_addr << 2) & 0x1FFFFU;
    for (std::uint32_t i = 0; i < 4U; ++i) mem_write_word(base + i, w[i]);
  }

  std::pair<std::uint32_t, std::uint32_t> read_csr(std::uint8_t s, std::uint32_t idx) const {
    const auto& buf = (s == 0) ? csr0 : csr1;
    const std::size_t off = std::size_t(idx & 0xFFFU) * 8U;
    return {load_le32(buf.data() + off), load_le32(buf.data() + off + 4U)};
  }

  int find_cache(std::uint32_t line_addr) const {
    const std::uint32_t set = line_addr & 31U;
    for (int w = 0; w < 4; ++w) {
      if (cache[set].ways[w].valid && cache[set].ways[w].line_addr == line_addr) return w;
    }
    return -1;
  }

  int find_vb(std::uint32_t line_addr) const {
    for (int i = 0; i < static_cast<int>(vb.size()); ++i) {
      if (vb[i].line_addr == line_addr) return i;
    }
    return -1;
  }

  int find_wbb(std::uint32_t line_addr) const {
    for (int i = 0; i < static_cast<int>(wbb.size()); ++i) {
      if (wbb[i].line_addr == line_addr) return i;
    }
    return -1;
  }

  int find_mshr(std::uint32_t line_addr) const {
    for (int i = 0; i < 4; ++i) {
      if (mshr[i].valid && mshr[i].line_addr == line_addr) return i;
    }
    return -1;
  }

  int find_free_mshr() const {
    for (int i = 0; i < 4; ++i) {
      if (!mshr[i].valid) return i;
    }
    return -1;
  }

  bool dram_has_pending_store_line(std::uint32_t line_addr) const {
    for (const auto& r : dram_q) {
      if ((r.kind == DramKind::STORE_S0 || r.kind == DramKind::STORE_S1) &&
          (r.addr >> 2) == line_addr) {
        return true;
      }
    }
    return false;
  }

  bool sb_has_word_ready(std::uint8_t s, std::uint32_t addr, std::uint32_t cycle, std::uint32_t& out_data) const {
    const auto& sb = st[s].store_buf;
    for (auto it = sb.rbegin(); it != sb.rend(); ++it) {
      if (it->addr == addr) {
        if (it->enqueue_cycle >= cycle) return false;
        out_data = it->data;
        return true;
      }
    }
    return false;
  }

  bool sb_has_line(std::uint8_t s, std::uint32_t line_addr) const {
    for (const auto& e : st[s].store_buf) {
      if ((e.addr >> 2) == line_addr) return true;
    }
    return false;
  }

  // Exact-word conflict check with older unretired ROB stores / UPDs!
  bool older_rob_store_conflict(std::uint8_t s, std::uint8_t rob_id, std::uint32_t addr) const {
    const auto& ss = st[s];
    std::uint8_t idx = ss.rob_head;
    for (std::uint8_t k = 0; k < ss.rob_count; ++k) {
      if (idx == rob_id) break;
      const auto& re = ss.rob[idx];
      if (re.valid) {
        const auto& u = re.uop;
        const bool is_store = (u.mode == 0U || u.mode == 2U) && (u.is_empty || u.is_last);
        if (is_store && u.dst_addr == addr) return true;
        if (u.mode == 1U && u.val != 0U && u.col_or_imm == addr) return true;
      }
      idx = static_cast<std::uint8_t>((idx + 1U) & 7U);
    }
    return false;
  }

  void apply_store_to_cache_and_buffers(std::uint32_t addr, std::uint32_t val) {
    const std::uint32_t line_addr = addr >> 2;
    const std::uint32_t woff = addr & 3U;
    const int cw = find_cache(line_addr);
    if (cw >= 0) {
      auto& ln = cache[line_addr & 31U].ways[cw];
      ln.words[woff] = val;
      ln.dirty = true;
    }
    const int vi = find_vb(line_addr);
    if (vi >= 0) {
      vb[vi].words[woff] = val;
      vb[vi].dirty = true;
    }
    const int wi = find_wbb(line_addr);
    if (wi >= 0) {
      wbb[wi].words[woff] = val;
    }
    const int mi = find_mshr(line_addr);
    if (mi >= 0 && mshr[mi].dram_done) {
      mshr[mi].words[woff] = val;
    }
  }

  bool install_cache_line(const CacheLine& new_line) {
    const std::uint32_t set = new_line.line_addr & 31U;
    const int vway = cache[set].victim();
    const bool has_ev = cache[set].ways[vway].valid;
    if (has_ev && vb.size() == 4U && vb.front().dirty && wbb.size() == 4U) {
      return false;
    }
    if (has_ev) {
      CacheLine ev = cache[set].ways[vway];
      set_marks[set] = true;
      if (ev.prefetched) {
        if (pf_debt < 7U) ++pf_debt;
      }
      if (vb.size() == 4U) {
        CacheLine vb_ev = vb.front();
        vb.pop_front();
        if (vb_ev.dirty) {
          wbb.push_back(WbbEntry{vb_ev.line_addr, vb_ev.words, false, 0, 0});
        }
      }
      vb.push_back(ev);
    }
    cache[set].ways[vway] = new_line;
    cache[set].touch(vway);
    return true;
  }

  void train_prefetcher(std::uint8_t stream, std::uint8_t row_tag, std::uint32_t line_addr) {
    const std::uint8_t key = row_tag;
    int hit = -1;
    int free_i = -1;
    int lru_i = 0;
    for (int i = 0; i < 8; ++i) {
      if (stride_tbl[i].valid && stride_tbl[i].tag_key == key) {
        hit = i;
        break;
      }
      if (!stride_tbl[i].valid && free_i < 0) free_i = i;
      if (stride_tbl[i].valid && stride_tbl[i].lru_seq < stride_tbl[lru_i].lru_seq) lru_i = i;
    }
    if (hit < 0) {
      const int idx = (free_i >= 0) ? free_i : lru_i;
      stride_tbl[idx] = StrideRow{true, key, line_addr, 0, 0, ++stride_seq};
      return;
    }
    auto& e = stride_tbl[hit];
    e.lru_seq = ++stride_seq;
    const std::int32_t diff = static_cast<std::int32_t>(line_addr) - static_cast<std::int32_t>(e.last_line);
    e.last_line = line_addr;
    if (diff == 0 || diff < -8 || diff > 7) {
      e.stride = 0;
      e.conf = 0;
      return;
    }
    if (e.conf == 0) {
      e.stride = diff;
      e.conf = 1;
      return;
    }
    if (diff == e.stride) {
      if (e.conf < 3U) ++e.conf;
      const std::int32_t pf_line_s = static_cast<std::int32_t>(line_addr) + e.stride;
      if (pf_line_s < 0 || pf_line_s >= 0x8000) return;
      const std::uint32_t pf_line = static_cast<std::uint32_t>(pf_line_s);
      if (pf_debt >= 7U) return;
      if (set_marks[pf_line & 31U]) return;
      if (find_cache(pf_line) >= 0 || find_vb(pf_line) >= 0 || find_mshr(pf_line) >= 0 || find_wbb(pf_line) >= 0) return;
      if (dram_has_pending_store_line(pf_line) || sb_has_line(0, pf_line) || sb_has_line(1, pf_line)) return;
      int res_i = -1;
      for (int i = 0; i < 4; ++i) if (!pf_res[i].valid) { res_i = i; break; }
      const int mi = find_free_mshr();
      if (res_i < 0 || mi < 0) return;
      pf_res[res_i] = PfReservation{true, pf_line, stream};
      mshr[mi] = MshrEntry{};
      mshr[mi].valid = true;
      mshr[mi].is_prefetch = true;
      mshr[mi].owner = stream;
      mshr[mi].line_addr = pf_line;
    } else {
      e.stride = diff;
      e.conf = 1;
    }
  }

  void clear_pf_res(std::uint32_t line_addr) {
    for (auto& r : pf_res) {
      if (r.valid && r.line_addr == line_addr) r.valid = false;
    }
  }

  void latch_next_beat(std::uint32_t cycle) {
    if (pending_beat.valid) return;
    // Urgent WBB drain (>=3) or idle WBB drain (no MSHR beats pending & dram_q empty)
    const bool wbb_urgent = (wbb.size() >= 3U);
    bool any_mshr_pending = false;
    for (int mi = 0; mi < 4; ++mi) {
      if (mshr[mi].valid && mshr[mi].beats_sent < 4U) { any_mshr_pending = true; break; }
    }
    auto try_latch_wbb = [&]() -> bool {
      for (auto& we : wbb) {
        if (we.beats_sent < 4U) {
          we.draining = true;
          const std::uint32_t addr = (we.line_addr << 2) | we.beats_sent;
          pending_beat = DramBeat{};
          pending_beat.valid = true;
          pending_beat.kind = DramKind::WB_BEAT;
          pending_beat.addr = addr;
          pending_beat.bank = (addr >> 15) & 3U;
          pending_beat.row = (addr >> 8) & 0x7FU;
          pending_beat.beat_idx = we.beats_sent;
          pending_beat.write_data = we.words[we.beats_sent];
          pending_beat.enqueue_cycle = cycle;
          ++we.beats_sent;
          return true;
        }
      }
      return false;
    };
    auto try_latch_mshr = [&]() -> bool {
      for (int mi = 0; mi < 4; ++mi) {
        auto& m = mshr[mi];
        if (m.valid && m.beats_sent < 4U) {
          const std::uint32_t addr = (m.line_addr << 2) | m.beats_sent;
          pending_beat = DramBeat{};
          pending_beat.valid = true;
          pending_beat.kind = DramKind::MISS_BEAT;
          pending_beat.addr = addr;
          pending_beat.bank = (addr >> 15) & 3U;
          pending_beat.row = (addr >> 8) & 0x7FU;
          pending_beat.mshr_idx = static_cast<std::uint32_t>(mi);
          pending_beat.beat_idx = m.beats_sent;
          pending_beat.enqueue_cycle = cycle;
          ++m.beats_sent;
          return true;
        }
      }
      return false;
    };

    if (wbb_urgent && try_latch_wbb()) return;
    // Continue any already-started WBB drain
    for (auto& we : wbb) {
      if (we.draining && we.beats_sent < 4U) {
        try_latch_wbb();
        return;
      }
    }
    if (try_latch_mshr()) return;
    if (!wbb.empty() && !any_mshr_pending && dram_q.empty()) {
      try_latch_wbb();
    }
  }

  void step_dram(std::uint32_t cycle) {
    // 1. Update per-bank PRE / ACT completion & idle auto-precharge
    for (int b = 0; b < 4; ++b) {
      auto& bk = banks[b];
      if (bk.precharging && cycle >= bk.pre_done_cycle) {
        bk.precharging = false;
        bk.row_open = false;
        bk.idle_cycles = 0;
        bk.row_hits = 0;
      }
      if (bk.activating && cycle >= bk.act_done_cycle) {
        bk.activating = false;
        bk.row_open = true;
        bk.open_row = bk.act_row;
        bk.pre_target_row = -1;
        bk.idle_cycles = 0;
        bk.row_hits = 0;
      }
      if (!bk.precharging && !bk.activating && bk.row_open && cycle >= bk.busy_until) {
        ++bk.idle_cycles;
        if (bk.idle_cycles >= 31U && cycle >= bk.pre_ready_until) {
          bool want_open = false;
          if (pending_beat.valid && pending_beat.bank == std::uint32_t(b) && pending_beat.row == bk.open_row) {
            want_open = true;
          }
          for (const auto& r : dram_q) {
            if (r.bank == std::uint32_t(b) && r.row == bk.open_row) {
              want_open = true;
              break;
            }
          }
          if (!want_open) {
            bk.precharging = true;
            bk.pre_done_cycle = cycle + 3U;
            bk.busy_until = std::max(bk.busy_until, cycle + 3U);
            bk.pre_target_row = -1;
            bk.idle_cycles = 0;
          }
        }
      }
    }

    // 2. Refresh timer & state
    ++ref_timer;
    if (ref_timer >= 1024U) {
      ref_timer = 0;
      ++ref_debt;
    }
    if (ref_debt > 0U && !refreshing) {
      ++ref_debt_age;
    } else {
      ref_debt_age = 0;
    }
    if (refreshing && cycle >= ref_done_cycle) {
      refreshing = false;
      if (ref_debt > 0U) --ref_debt;
      for (int b = 0; b < 4; ++b) {
        banks[b].row_open = false;
        banks[b].precharging = false;
        banks[b].activating = false;
        banks[b].pre_target_row = -1;
        banks[b].idle_cycles = 0;
        banks[b].row_hits = 0;
      }
    }

    // 3. Complete returning read beats (rd_lat = 7 cycles) & in-flight writes
    bool mshr_ret_this_cyc = false;
    for (int mi = 0; mi < 4; ++mi) {
      auto& m = mshr[mi];
      if (!m.valid || m.dram_done || m.ret_pipe.empty()) continue;
      if (cycle >= m.ret_pipe.front().first) {
        m.ret_pipe.pop_front();
        ++m.beats_done;
        if (m.beats_done == 4U) {
          m.dram_done = true;
          m.inst_cycle = cycle + 1U;
          clear_pf_res(m.line_addr);
          mshr_ret_this_cyc = true;
        }
      }
    }

    while (!inflight_wr.empty() && cycle >= inflight_wr.front().done_cycle) {
      const auto w = inflight_wr.front();
      inflight_wr.pop_front();
      mem_write_word(w.addr, w.data);
      if (w.kind == DramKind::WB_BEAT) {
        const std::uint32_t la = w.addr >> 2;
        for (auto wit = wbb.begin(); wit != wbb.end(); ++wit) {
          if (wit->line_addr == la && wit->draining) {
            ++wit->beats_done;
            if (wit->beats_done == 4U) wbb.erase(wit);
            break;
          }
        }
      } else {
        apply_store_to_cache_and_buffers(w.addr, w.data);
      }
    }

    // 4. Opportunistic idle refresh check BEFORE pushing new beats if completely idle
    auto any_inflight_beats = [&]() -> bool {
      if (!inflight_wr.empty()) return true;
      for (int mi = 0; mi < 4; ++mi) {
        if (mshr[mi].valid && !mshr[mi].ret_pipe.empty()) return true;
      }
      return false;
    };
    auto any_bank_busy = [&]() -> bool {
      for (int b = 0; b < 4; ++b) {
        if (cycle < banks[b].busy_until || banks[b].precharging || banks[b].activating) return true;
      }
      return false;
    };
    if (!refreshing && ref_debt > 0U && dram_q.empty() && !pending_beat.valid && !any_inflight_beats() && !any_bank_busy()) {
      bool any_open = false;
      bool can_pre_all = true;
      for (int b = 0; b < 4; ++b) {
        if (banks[b].row_open) {
          any_open = true;
          if (cycle < banks[b].pre_ready_until) can_pre_all = false;
        }
      }
      if (can_pre_all) {
        refreshing = true;
        const std::uint32_t pre_cost = any_open ? 3U : 0U;
        ref_done_cycle = cycle + pre_cost + 8U;
        for (int b = 0; b < 4; ++b) {
          banks[b].busy_until = ref_done_cycle;
          banks[b].idle_cycles = 0;
        }
      }
    }

    // 5. Drain 1-beat ready/valid latch (MSHR / WBB beat) into dram_q (blocked if 4th beat returned!)
    if (pending_beat.valid && dram_q.size() < 8U && !mshr_ret_this_cyc) {
      pending_beat.enqueue_cycle = cycle;
      pending_beat.age = 0;
      dram_q.push_back(pending_beat);
      pending_beat.valid = false;
    }

    // 6. Store Buffer 1-word beat push to dram_q (pop happens after Gather at free_cycle = cycle + 2)
    for (int s = 0; s < 2; ++s) {
      if (dram_q.size() < 8U && cycle >= st[s].sb_next_drain_cycle) {
        for (auto& e : st[s].store_buf) {
          if (!e.sent_to_dram) {
            e.sent_to_dram = true;
            e.free_cycle = cycle + 2U;
            DramBeat req{};
            req.valid = true;
            req.kind = (s == 0) ? DramKind::STORE_S0 : DramKind::STORE_S1;
            req.addr = e.addr;
            req.bank = (req.addr >> 15) & 3U;
            req.row = (req.addr >> 8) & 0x7FU;
            req.write_data = e.data;
            req.enqueue_cycle = cycle;
            req.age = 0;
            dram_q.push_back(req);
            apply_store_to_cache_and_buffers(e.addr, e.data);
            st[s].sb_next_drain_cycle = cycle + 2U;
            break;
          }
        }
      }
    }

    // 7. Age waiting beats in dram_q
    for (auto& r : dram_q) ++r.age;

    // 8. Refresh trigger (forced or idle)
    if (!refreshing && ref_debt > 0U) {
      const bool forced = (ref_debt_age >= 64U || ref_debt >= 2U);
      const bool opp_idle = dram_q.empty() && !pending_beat.valid;
      if ((opp_idle || forced) && !any_inflight_beats() && !any_bank_busy()) {
        bool any_open = false;
        bool can_pre_all = true;
        for (int b = 0; b < 4; ++b) {
          if (banks[b].row_open) {
            any_open = true;
            if (cycle < banks[b].pre_ready_until) can_pre_all = false;
          }
        }
        if (can_pre_all) {
          refreshing = true;
          const std::uint32_t pre_cost = any_open ? 3U : 0U;
          ref_done_cycle = cycle + pre_cost + 8U;
          for (int b = 0; b < 4; ++b) {
            banks[b].busy_until = ref_done_cycle;
            banks[b].idle_cycles = 0;
          }
          return;
        }
      }
      if (forced) return;
    }
    if (refreshing) return;

    // 9. Single shared DRAM command bus (1 command per cycle: RD / WR / ACT / PRE)
    auto has_hazard = [&](int idx) -> bool {
      const auto& r = dram_q[idx];
      const bool is_wr = (r.kind != DramKind::MISS_BEAT);
      for (int j = 0; j < idx; ++j) {
        if ((dram_q[j].addr >> 2) == (r.addr >> 2)) {
          if (dram_q[j].kind != DramKind::MISS_BEAT || is_wr) return true;
        }
      }
      return false;
    };

    enum class CmdKind { NONE, PRE, ACT, RD, WR };
    struct CmdCand {
      CmdKind kind = CmdKind::NONE;
      int q_idx = -1;
      int bank = -1;
      std::uint32_t age = 0;
      bool urgent = false;
    };

    constexpr std::uint32_t kAgeTh = 16U;
    constexpr std::uint32_t kHitCap = 16U;

    std::vector<CmdCand> cands;
    cands.reserve(4);
    for (int b = 0; b < 4; ++b) {
      const auto& bk = banks[b];
      if (bk.precharging || bk.activating || cycle < bk.busy_until) continue;

      std::vector<int> breqs;
      for (int i = 0; i < static_cast<int>(dram_q.size()); ++i) {
        if (dram_q[i].bank == std::uint32_t(b) && !has_hazard(i)) breqs.push_back(i);
      }
      if (breqs.empty()) continue;

      auto pick_best_req = [&](const std::vector<int>& pool) -> int {
        int best_i = pool[0];
        for (int idx : pool) {
          const auto& a = dram_q[idx];
          const auto& c = dram_q[best_i];
          const bool au = (a.age >= kAgeTh);
          const bool cu = (c.age >= kAgeTh);
          if (au != cu) { if (au) best_i = idx; continue; }
          if (a.age != c.age) { if (a.age > c.age) best_i = idx; continue; }
          if (idx < best_i) best_i = idx;
        }
        return best_i;
      };

      if (!bk.row_open) {
        std::vector<int> pool = breqs;
        if (bk.pre_target_row >= 0) {
          std::vector<int> p2;
          for (int idx : breqs) {
            if (static_cast<std::int32_t>(dram_q[idx].row) == bk.pre_target_row) p2.push_back(idx);
          }
          if (!p2.empty()) pool = std::move(p2);
        }
        const int qi = pick_best_req(pool);
        cands.push_back(CmdCand{CmdKind::ACT, qi, b, dram_q[qi].age, dram_q[qi].age >= kAgeTh});
      } else {
        std::vector<int> hits;
        std::vector<int> misses;
        for (int idx : breqs) {
          if (dram_q[idx].row == bk.open_row) hits.push_back(idx);
          else misses.push_back(idx);
        }
        bool want_pre = false;
        if (hits.empty()) {
          want_pre = true;
        } else if (!misses.empty() && bk.row_hits > 0U) {
          std::uint32_t max_ma = 0, max_ha = 0;
          for (int idx : misses) max_ma = std::max(max_ma, dram_q[idx].age);
          for (int idx : hits) max_ha = std::max(max_ha, dram_q[idx].age);
          if (bk.row_hits >= kHitCap || (max_ma >= kAgeTh && max_ma > max_ha)) {
            want_pre = true;
          }
        }
        if (want_pre) {
          const int qi = pick_best_req(misses);
          if (cycle >= bk.pre_ready_until) {
            cands.push_back(CmdCand{CmdKind::PRE, qi, b, dram_q[qi].age, dram_q[qi].age >= kAgeTh});
          }
        } else {
          // Filter hits that are eligible on data bus / tWTR
          std::vector<int> ready_hits;
          for (int idx : hits) {
            const bool is_wr = (dram_q[idx].kind != DramKind::MISS_BEAT);
            if (cycle < data_bus_busy_until) continue;
            if (!is_wr && last_was_write && cycle < last_wr_cycle + 4U) continue;
            ready_hits.push_back(idx);
          }
          if (!ready_hits.empty()) {
            const int qi = pick_best_req(ready_hits);
            const bool is_wr = (dram_q[qi].kind != DramKind::MISS_BEAT);
            cands.push_back(CmdCand{is_wr ? CmdKind::WR : CmdKind::RD, qi, b, dram_q[qi].age, dram_q[qi].age >= kAgeTh});
          }
        }
      }
    }

    if (!cands.empty()) {
      auto best_it = std::max_element(cands.begin(), cands.end(), [&](const CmdCand& a, const CmdCand& b) {
        if (a.urgent != b.urgent) return !a.urgent;
        auto tier = [&](CmdKind k) -> int {
          if (k == CmdKind::RD) return last_was_write ? 1 : 2;
          if (k == CmdKind::WR) return last_was_write ? 2 : 1;
          return 0;
        };
        const int ta = tier(a.kind);
        const int tb = tier(b.kind);
        if (ta != tb) return ta < tb;
        if (a.age != b.age) return a.age < b.age;
        return a.q_idx > b.q_idx;
      });
      const CmdCand chosen = *best_it;
      auto& bk = banks[chosen.bank];
      const DramBeat req = dram_q[chosen.q_idx];

      if (chosen.kind == CmdKind::RD) {
        auto& m = mshr[req.mshr_idx];
        m.words[req.beat_idx] = mem_read_word(req.addr);
        m.ret_pipe.push_back({cycle + 7U, req.beat_idx});
        bk.busy_until = cycle + 2U;
        bk.idle_cycles = 0;
        ++bk.row_hits;
        data_bus_busy_until = cycle + 2U;
        last_was_write = false;
        last_rd_cycle = cycle;
        dram_q.erase(dram_q.begin() + chosen.q_idx);
      } else if (chosen.kind == CmdKind::WR) {
        inflight_wr.push_back(InflightWrite{cycle + 2U, req.kind, req.addr, req.write_data});
        bk.busy_until = cycle + 2U;
        bk.pre_ready_until = std::max(bk.pre_ready_until, cycle + 5U); // tWR = 5
        bk.idle_cycles = 0;
        ++bk.row_hits;
        data_bus_busy_until = cycle + 2U;
        last_was_write = true;
        last_wr_cycle = cycle;
        dram_q.erase(dram_q.begin() + chosen.q_idx);
      } else if (chosen.kind == CmdKind::ACT) {
        bk.activating = true;
        bk.act_start_cycle = cycle;
        bk.act_done_cycle = cycle + 3U;
        bk.act_row = req.row;
        bk.busy_until = cycle + 3U;
        bk.pre_ready_until = cycle + 7U; // tRAS = 7
        bk.idle_cycles = 0;
      } else if (chosen.kind == CmdKind::PRE) {
        bk.precharging = true;
        bk.pre_done_cycle = cycle + 3U;
        bk.busy_until = cycle + 3U;
        bk.pre_target_row = static_cast<std::int32_t>(req.row);
        bk.idle_cycles = 0;
      }
    }
  }

  void run(std::uint32_t& out_cycles) {
    for (int s = 0; s < 2; ++s) {
      if (st[s].num_rows == 0U) st[s].fetch_done = true;
    }

    for (std::uint32_t cycle = 1U; cycle <= kSimCycleLimit; ++cycle) {
      // ================================================================
      // 1a. Per-stream Retire
      // ================================================================
      for (int s = 0; s < 2; ++s) {
        auto& ss = st[s];
        if (ss.rob_count == 0U) continue;
        auto& head = ss.rob[ss.rob_head];
        if (head.in_exec) {
          if (head.rem_cycles > 0U) --head.rem_cycles;
          if (head.rem_cycles == 0U) {
            const auto& u = head.uop;
            const bool needs_store = (u.mode == 0U || u.mode == 2U) && (u.is_empty || u.is_last);
            if (!needs_store || ss.store_buf.size() < 4U) {
              std::uint32_t res = 0;
              if (u.is_empty) {
                res = 0;
                ss.acc = 0;
              } else if (u.mode == 1U) {
                res = (u.val == 0U) ? 0U : head.mem_word;
              } else {
                if (u.val == 0U) {
                  res = u.is_last ? ss.acc : 0U;
                } else {
                  const std::uint32_t opnd = (u.mode == 2U)
                      ? static_cast<std::uint32_t>(sign_extend_17(u.col_or_imm))
                      : head.mem_word;
                  const std::uint32_t prod = opnd * u.val;
                  ss.acc += prod;
                  res = u.is_last ? ss.acc : prod;
                }
              }
              ss.digest = rotl32(ss.digest, 5U) ^ res;
              ++ss.retired;
              ++total_ops;
              if (needs_store) {
                ss.store_buf.push_back(StoreBufEntry{u.dst_addr, ss.acc, cycle, false, 0});
                ss.acc = 0;
              }
              head.valid = false;
              head.ready = false;
              head.in_exec = false;
              ss.rob_head = static_cast<std::uint8_t>((ss.rob_head + 1U) & 7U);
              --ss.rob_count;
            }
          }
        }
      }

      // ================================================================
      // 1b. DRAM Step
      // ================================================================
      step_dram(cycle);

      // ================================================================
      // 2. Complete MSHR fills into cache & deliver waiter 0 (1 cycle after 4th beat returns)
      // ================================================================
      std::array<bool, 2> resp_used = {false, false};

      for (int i = 0; i < 4; ++i) {
        auto& m = mshr[i];
        if (!m.valid || !m.dram_done || cycle < m.inst_cycle) continue;
        if (!m.installed) {
          const std::uint32_t set = m.line_addr & 31U;
          const int vway = cache[set].victim();
          const bool will_evict = cache[set].ways[vway].valid;
          if (will_evict && !m.evict_stalled) {
            m.evict_stalled = true;
            continue;
          }
          CacheLine ln{};
          ln.valid = true;
          ln.dirty = false;
          ln.prefetched = m.is_prefetch && m.waiters.empty();
          ln.owner = m.owner;
          ln.line_addr = m.line_addr;
          ln.words = m.words;
          if (!m.waiters.empty()) {
            const auto& w0 = m.waiters[0];
            if (!resp_used[w0.stream]) {
              if (!install_cache_line(ln)) continue;
              m.installed = true;
              const std::uint32_t woff = w0.addr & 3U;
              std::uint32_t ret_val = m.words[woff];
              if (w0.mode == 1U) {
                ret_val = ret_val + w0.val;
                m.words[woff] = ret_val;
                const int cw = find_cache(m.line_addr);
                if (cw >= 0) {
                  cache[m.line_addr & 31U].ways[cw].words[woff] = ret_val;
                  cache[m.line_addr & 31U].ways[cw].dirty = true;
                }
                cache_port_busy_until = cycle + 2U;
              }
              auto& re = st[w0.stream].rob[w0.rob_id];
              re.mem_word = ret_val;
              re.ready = true;
              re.ready_cycle = cycle + 1U;
              resp_used[w0.stream] = true;
              m.drain_idx = 1;
              if (m.drain_idx >= m.waiters.size()) m.valid = false;
            }
          } else {
            if (install_cache_line(ln)) m.valid = false;
          }
        }
      }

      // ================================================================
      // 3. Gather Service (NOTE: misses/MSHR-merges do NOT need resp_used!)
      // ================================================================
      for (auto& g : gather) if (g.valid) ++g.age;

      if (cycle >= cache_port_busy_until) {
        auto is_eligible = [&](const GatherEntry& g) -> bool {
          if (!g.valid) return false;
          if (older_rob_store_conflict(g.stream, g.rob_id, g.addr)) return false;
          const std::uint32_t la = g.addr >> 2;
          std::uint32_t fwd = 0;
          if (g.mode == 0U && sb_has_word_ready(g.stream, g.addr, cycle, fwd)) {
            return !resp_used[g.stream];
          }
          if (sb_has_line(g.stream, la) || sb_has_line(1U - g.stream, la)) return false;
          if (find_cache(la) >= 0 || find_vb(la) >= 0 || find_wbb(la) >= 0) {
            return !resp_used[g.stream];
          }
          const int mi = find_mshr(la);
          if (mi >= 0) {
            if (mshr[mi].installed) return false;
            if (g.mode == 1U) return false;
            return mshr[mi].waiters.size() < 4U;
          }
          return (find_free_mshr() >= 0);
        };

        auto base_key = [&](const GatherEntry& g) -> std::array<std::uint32_t, 4> {
          return {
            (starve[g.stream] >= 3U) ? 1U : 0U,
            (g.age >= 6U) ? 1U : 0U,
            (has_recent_line && (g.addr >> 2) == recent_line) ? 1U : 0U,
            g.age
          };
        };

        std::vector<int> elig;
        for (int i = 0; i < 8; ++i) {
          if (is_eligible(gather[i])) elig.push_back(i);
        }

        if (!elig.empty()) {
          auto best_bk = base_key(gather[elig[0]]);
          for (int i : elig) {
            const auto bk = base_key(gather[i]);
            if (bk > best_bk) best_bk = bk;
          }
          std::vector<int> tied;
          bool has_s0 = false, has_s1 = false;
          for (int i : elig) {
            if (base_key(gather[i]) == best_bk) {
              tied.push_back(i);
              if (gather[i].stream == 0U) has_s0 = true; else has_s1 = true;
            }
          }
          int best_g = tied[0];
          for (int i : tied) {
            const bool ir = (gather[i].stream == grant_rr);
            const bool br = (gather[best_g].stream == grant_rr);
            if (ir != br) { if (ir) best_g = i; continue; }
            if (gather[i].arrival_seq < gather[best_g].arrival_seq) best_g = i;
          }

          GatherEntry g = gather[best_g];
          const std::uint32_t la = g.addr >> 2;
          int coal_g = -1;
          if (g.mode == 0U) {
            std::uint64_t best_seq = ~0ULL;
            for (int i = 0; i < 8; ++i) {
              if (i == best_g || !gather[i].valid) continue;
              if (gather[i].stream != g.stream && gather[i].mode == 0U &&
                  (gather[i].addr >> 2) == la && is_eligible(gather[i])) {
                if (gather[i].arrival_seq < best_seq) {
                  best_seq = gather[i].arrival_seq;
                  coal_g = i;
                }
              }
            }
          }

          has_recent_line = true;
          recent_line = la;
          const bool granted_s0 = (g.stream == 0U) || (coal_g >= 0 && gather[coal_g].stream == 0U);
          const bool granted_s1 = (g.stream == 1U) || (coal_g >= 0 && gather[coal_g].stream == 1U);
          auto has_waiting = [&](std::uint8_t s) {
            for (int i = 0; i < 8; ++i) if (gather[i].valid && gather[i].stream == s) return true;
            return false;
          };
          if (granted_s0) starve[0] = 0; else if (has_waiting(0)) ++starve[0];
          if (granted_s1) starve[1] = 0; else if (has_waiting(1)) ++starve[1];
          // Flip grant_rr on tie!
          if (has_s0 && has_s1) grant_rr = 1U - g.stream;

          auto serve_one = [&](const GatherEntry& ge, bool is_primary) {
            const std::uint32_t gla = ge.addr >> 2;
            const std::uint32_t woff = ge.addr & 3U;
            std::uint32_t fwd = 0;
            if (ge.mode == 0U && sb_has_word_ready(ge.stream, ge.addr, cycle, fwd)) {
              st[ge.stream].rob[ge.rob_id].mem_word = fwd;
              st[ge.stream].rob[ge.rob_id].ready = true;
              st[ge.stream].rob[ge.rob_id].ready_cycle = cycle;
              resp_used[ge.stream] = true;
              return;
            }
            const int cw = find_cache(gla);
            if (cw >= 0) {
              auto& ln = cache[gla & 31U].ways[cw];
              ln.prefetched = false;
              cache[gla & 31U].touch(cw);
              std::uint32_t rv = ln.words[woff];
              if (ge.mode == 1U) {
                rv += ge.val;
                ln.words[woff] = rv;
                ln.dirty = true;
                cache_port_busy_until = cycle + 2U;
              }
              st[ge.stream].rob[ge.rob_id].mem_word = rv;
              st[ge.stream].rob[ge.rob_id].ready = true;
              st[ge.stream].rob[ge.rob_id].ready_cycle = cycle;
              resp_used[ge.stream] = true;
              return;
            }
            const int vi = find_vb(gla);
            if (vi >= 0) {
              CacheLine hit_ln = vb[vi];
              vb.erase(vb.begin() + vi);
              hit_ln.prefetched = false;
              const std::uint32_t set = gla & 31U;
              const int vway = cache[set].victim();
              if (cache[set].ways[vway].valid) {
                CacheLine ev = cache[set].ways[vway];
                set_marks[set] = true;
                vb.push_back(ev);
              }
              cache[set].ways[vway] = hit_ln;
              cache[set].touch(vway);
              auto& ln = cache[set].ways[vway];
              std::uint32_t rv = ln.words[woff];
              if (ge.mode == 1U) {
                rv += ge.val;
                ln.words[woff] = rv;
                ln.dirty = true;
                cache_port_busy_until = cycle + 2U;
              }
              st[ge.stream].rob[ge.rob_id].mem_word = rv;
              st[ge.stream].rob[ge.rob_id].ready = true;
              st[ge.stream].rob[ge.rob_id].ready_cycle = cycle;
              resp_used[ge.stream] = true;
              return;
            }
            const int wi = find_wbb(gla);
            if (wi >= 0) {
              std::uint32_t rv = wbb[wi].words[woff];
              if (ge.mode == 1U) {
                rv += ge.val;
                wbb[wi].words[woff] = rv;
                cache_port_busy_until = cycle + 2U;
              }
              st[ge.stream].rob[ge.rob_id].mem_word = rv;
              st[ge.stream].rob[ge.rob_id].ready = true;
              st[ge.stream].rob[ge.rob_id].ready_cycle = cycle;
              resp_used[ge.stream] = true;
              return;
            }
            int mi = find_mshr(gla);
            if (mi >= 0) {
              mshr[mi].waiters.push_back(MshrWaiter{ge.stream, ge.rob_id, ge.mode, ge.addr, ge.val});
              return;
            }
            mi = find_free_mshr();
            mshr[mi] = MshrEntry{};
            mshr[mi].valid = true;
            mshr[mi].is_prefetch = false;
            mshr[mi].owner = ge.stream;
            mshr[mi].line_addr = gla;
            mshr[mi].waiters.push_back(MshrWaiter{ge.stream, ge.rob_id, ge.mode, ge.addr, ge.val});
            if (is_primary) {
              train_prefetcher(ge.stream, ge.row_tag, gla);
            }
          };

          gather[best_g].valid = false;
          if (coal_g >= 0) {
            GatherEntry cg = gather[coal_g];
            gather[coal_g].valid = false;
            serve_one(g, true);
            serve_one(cg, false);
          } else {
            serve_one(g, true);
          }
        }
      }

      // ================================================================
      // 4. Drain remaining MSHR merged waiters (1 waiter per cycle!)
      // ================================================================
      for (int i = 0; i < 4; ++i) {
        auto& m = mshr[i];
        if (!m.valid || !m.installed) continue;
        if (m.drain_idx < m.waiters.size()) {
          const auto& w = m.waiters[m.drain_idx];
          if (!resp_used[w.stream]) {
            const std::uint32_t woff = w.addr & 3U;
            std::uint32_t ret_val = m.words[woff];
            if (w.mode == 1U) {
              ret_val += w.val;
              m.words[woff] = ret_val;
              const int cw = find_cache(m.line_addr);
              if (cw >= 0) {
                cache[m.line_addr & 31U].ways[cw].words[woff] = ret_val;
                cache[m.line_addr & 31U].ways[cw].dirty = true;
              }
            }
            st[w.stream].rob[w.rob_id].mem_word = ret_val;
            st[w.stream].rob[w.rob_id].ready = true;
            st[w.stream].rob[w.rob_id].ready_cycle = cycle + 1U;
            resp_used[w.stream] = true;
            ++m.drain_idx;
          }
        }
        if (m.drain_idx >= m.waiters.size()) m.valid = false;
      }

      // ================================================================
      // 4a. Pop Store Buffer entries whose 2-cycle drain dwell finished (after Gather so forwardable on cycle+2!)
      // ================================================================
      for (int s = 0; s < 2; ++s) {
        if (!st[s].store_buf.empty() && st[s].store_buf.front().sent_to_dram &&
            cycle >= st[s].store_buf.front().free_cycle) {
          st[s].store_buf.pop_front();
        }
      }

      // ================================================================
      // 4b. Latch next MSHR / WBB 1-word beat into pending_beat for next cycle!
      // ================================================================
      latch_next_beat(cycle);

      // ================================================================
      // 5. Per-stream Execute start (in-place at ROB head)
      // ================================================================
      for (int s = 0; s < 2; ++s) {
        auto& ss = st[s];
        if (ss.rob_count > 0U) {
          auto& h2 = ss.rob[ss.rob_head];
          if (!h2.in_exec && h2.ready && cycle >= h2.ready_cycle) {
            const auto& u = h2.uop;
            std::uint32_t cyc = 1U;
            if (!u.is_empty && u.val != 0U && (u.mode == 0U || u.mode == 2U)) {
              cyc = mul_cycles(u.val) + (u.is_last ? 1U : 0U);
            }
            h2.in_exec = true;
            h2.rem_cycles = cyc;
          }
        }
      }

      // ================================================================
      // 6. Gather Admission + Dispatch (CSR FIFO -> ROB + Gather)
      // ================================================================
      std::array<bool, 2> wants_gather = {false, false};
      for (int s = 0; s < 2; ++s) {
        auto& ss = st[s];
        if (!ss.csr_fifo.empty() && ss.rob_count < 8U) {
          const Uop& u = ss.csr_fifo.front();
          const bool needs_mem = !u.is_empty && u.val != 0U && (u.mode == 0U || u.mode == 1U);
          if (!needs_mem) {
            const std::uint8_t rid = ss.rob_tail;
            ss.rob[rid] = RobEntry{true, true, cycle, false, 0, u, 0};
            ss.rob_tail = static_cast<std::uint8_t>((ss.rob_tail + 1U) & 7U);
            ++ss.rob_count;
            ss.csr_fifo.pop_front();
          } else {
            wants_gather[s] = true;
          }
        }
      }

      int free_slots = 0;
      for (const auto& g : gather) if (!g.valid) ++free_slots;
      auto admit_stream = [&](int s) {
        auto& ss = st[s];
        int slot = -1;
        for (int i = 0; i < 8; ++i) if (!gather[i].valid) { slot = i; break; }
        if (slot < 0) return;
        const Uop u = ss.csr_fifo.front();
        ss.csr_fifo.pop_front();
        const std::uint8_t rid = ss.rob_tail;
        ss.rob[rid] = RobEntry{true, false, 0, false, 0, u, 0};
        ss.rob_tail = static_cast<std::uint8_t>((ss.rob_tail + 1U) & 7U);
        ++ss.rob_count;
        gather[slot] = GatherEntry{
            true, static_cast<std::uint8_t>(s), rid, u.mode,
            u.row_tag, u.col_or_imm, u.val, ++gather_seq, 0};
      };

      if (wants_gather[0] && wants_gather[1]) {
        if (free_slots >= 2) {
          admit_stream(0);
          admit_stream(1);
        } else if (free_slots == 1) {
          admit_stream(admit_rr);
          admit_rr = static_cast<std::uint8_t>(1U - admit_rr);
        }
      } else if (wants_gather[0] && free_slots >= 1) {
        admit_stream(0);
      } else if (wants_gather[1] && free_slots >= 1) {
        admit_stream(1);
      }

      // ================================================================
      // 7. Per-stream CSR Fetcher -> 8-entry CSR FIFO
      // ================================================================
      for (int s = 0; s < 2; ++s) {
        auto& ss = st[s];
        if (ss.fetch_done || ss.csr_fifo.size() >= 8U) continue;
        if (!ss.in_row) {
          if (ss.row_idx >= ss.num_rows) {
            ss.fetch_done = true;
            continue;
          }
          const std::uint32_t hdr_idx = ss.row_base + ss.row_idx;
          if (hdr_idx >= 4096U) { error = true; return; }
          const auto [lo, hi] = read_csr(static_cast<std::uint8_t>(s), hdr_idx);
          const std::uint8_t mode = static_cast<std::uint8_t>((lo >> 17) & 3U);
          const std::uint32_t dst = lo & 0x1FFFFU;
          const std::uint32_t ent_off = (hi >> 16) & 0xFFFFU;
          const std::uint32_t nnz = hi & 0xFFFFU;
          if (mode > 2U || (mode == 1U && (nnz == 0U || dst != 0U))) { error = true; return; }
          if (nnz == 0U) {
            Uop u{};
            u.mode = mode;
            u.is_empty = true;
            u.is_last = true;
            u.dst_addr = dst;
            ss.csr_fifo.push_back(u);
            ++ss.row_idx;
            if (ss.row_idx >= ss.num_rows) ss.fetch_done = true;
          } else {
            ss.cur_mode = mode;
            ss.cur_dst = dst;
            ss.ent_cursor = ss.ent_base + ent_off;
            ss.rem_nnz = nnz;
            ss.in_row = true;
          }
        } else {
          if (ss.ent_cursor >= 4096U) { error = true; return; }
          const auto [lo, hi] = read_csr(static_cast<std::uint8_t>(s), ss.ent_cursor);
          Uop u{};
          u.mode = ss.cur_mode;
          u.is_empty = false;
          u.is_last = (ss.rem_nnz == 1U);
          u.row_tag = static_cast<std::uint8_t>((lo >> 17) & 0x1FU);
          u.dst_addr = ss.cur_dst;
          u.col_or_imm = lo & 0x1FFFFU;
          u.val = hi;
          ss.csr_fifo.push_back(u);
          ++ss.ent_cursor;
          --ss.rem_nnz;
          if (ss.rem_nnz == 0U) {
            ss.in_row = false;
            ++ss.row_idx;
            if (ss.row_idx >= ss.num_rows) ss.fetch_done = true;
          }
        }
      }

      // ================================================================
      // 8. Checkpoints
      // ================================================================
      while (total_ops >= next_ckpt_target) {
        if (ckpts.size() < kSimMaxCheckpoints) {
          ckpts.push_back({cycle - last_ckpt_cycle, st[0].digest, st[1].digest});
        }
        last_ckpt_cycle = cycle;
        next_ckpt_target += 128U;
      }

      // ================================================================
      // 9. Completion check
      // ================================================================
      bool streams_done = true;
      for (int s = 0; s < 2; ++s) {
        const auto& ss = st[s];
        if (!ss.fetch_done || !ss.csr_fifo.empty() || ss.rob_count > 0U || !ss.store_buf.empty()) {
          streams_done = false;
          break;
        }
      }
      bool mem_done = wbb.empty() && dram_q.empty() && !pending_beat.valid && inflight_wr.empty() && !refreshing;
      for (int i = 0; i < 4; ++i) if (mshr[i].valid) mem_done = false;
      for (int i = 0; i < 8; ++i) if (gather[i].valid) mem_done = false;

      if (streams_done && mem_done) {
        for (const auto& set : cache) {
          for (const auto& ln : set.ways) {
            if (ln.valid && ln.dirty) mem_write_line(ln.line_addr, ln.words);
          }
        }
        for (const auto& ln : vb) {
          if (ln.valid && ln.dirty) mem_write_line(ln.line_addr, ln.words);
        }
        out_cycles = cycle;
        return;
      }
    }
    error = true;
    out_cycles = kSimCycleLimit;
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
  cycles = 0;

  CoreSim sim(data_, csr0_, csr1_);
  sim.st[0].row_base = stream_regs_[0];
  sim.st[0].num_rows = stream_regs_[1];
  sim.st[0].ent_base = stream_regs_[2];
  sim.st[1].row_base = stream_regs_[3];
  sim.st[1].num_rows = stream_regs_[4];
  sim.st[1].ent_base = stream_regs_[5];

  sim.run(cycles);

  last_cycles_ = cycles;
  total_ops_ = sim.total_ops;
  digest_[0] = sim.st[0].digest;
  digest_[1] = sim.st[1].digest;
  for (const auto& c : sim.ckpts) {
    pending_checkpoints_.push_back(Checkpoint{c[0], c[1], c[2]});
  }
  status_ &= ~1U;
  if (sim.error) {
    status_ |= 4U;
  } else {
    status_ |= 2U;
  }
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
