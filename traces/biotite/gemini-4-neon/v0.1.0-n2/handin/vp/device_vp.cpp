#include "device_vp.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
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

inline std::uint32_t rotl32(std::uint32_t x, unsigned r = 5U) {
  return (x << r) | (x >> (32U - r));
}

inline std::uint32_t sext17(std::uint32_t v) {
  v &= 0x1FFFFU;
  if (v & 0x10000U) v |= 0xFFFE0000U;
  return v;
}

inline std::uint32_t mul_cycles(std::uint32_t val) {
  const std::uint32_t mag = (val & 0x80000000U) ? (~val + 1U) : val;
  if (mag <= 0x000000FFU) return 1U;
  if (mag <= 0x0000FFFFU) return 2U;
  if (mag <= 0x00FFFFFFU) return 3U;
  return 4U;
}

inline std::uint32_t addr_bank(std::uint32_t word_addr) {
  return (word_addr >> 15) & 3U;
}

inline std::uint32_t addr_row(std::uint32_t word_addr) {
  return (word_addr >> 8) & 0x7FU;
}

inline std::uint32_t line_bank(std::uint32_t line) {
  return (line >> 13) & 3U;
}

inline std::uint32_t line_row(std::uint32_t line) {
  return (line >> 6) & 0x7FU;
}

inline std::uint32_t line_set(std::uint32_t line) {
  return line & 0x1FU;
}

inline std::uint32_t line_tag(std::uint32_t line) {
  return (line >> 5) & 0x3FFU;
}

struct MicroOp {
  std::uint8_t mode = 0;      // 0=SPMV, 1=UPD, 2=CONST_MAC
  bool is_empty = false;
  bool is_last = false;
  std::uint32_t dst = 0;
  std::uint32_t operand = 0;  // 17-bit col or imm
  std::uint32_t val = 0;
  std::uint8_t row_tag = 0;
};

struct RobEntry {
  std::uint64_t id = 0;
  MicroOp op{};
  bool data_ready = false;
  std::uint32_t ready_cycle = 0;
  std::uint32_t loaded_word = 0;  // for SPMV: x[col]; for UPD: new_word
  bool exec_started = false;
  std::uint32_t exec_rem = 0;
  bool finalize_pending = false;  // +1 row-final cycle for nonzero SPMV/CONST_MAC
};

struct StoreBufEntry {
  std::uint32_t addr = 0;
  std::uint32_t data = 0;
  std::uint32_t insert_cycle = 0;
};

struct GatherEntry {
  std::uint8_t stream = 0;
  std::uint64_t rob_id = 0;
  std::uint32_t addr = 0;
  std::uint32_t line = 0;
  std::uint8_t word_off = 0;
  bool is_upd = false;
  std::uint32_t val = 0;
  std::uint8_t row_tag = 0;
  std::uint32_t admit_cycle = 0;
  std::uint64_t seq = 0;
};

struct CacheWay {
  bool valid = false;
  bool dirty = false;
  std::uint8_t owner = 0;
  std::uint32_t tag = 0;
  std::array<std::uint32_t, 4> words{};
};

struct CacheSet {
  std::array<CacheWay, 4> ways{};
  std::uint8_t b0 = 0;
  std::uint8_t b1 = 0;
  std::uint8_t b2 = 0;

  void touch(unsigned w) {
    if (w == 0) { b0 = 1; b1 = 1; }
    else if (w == 1) { b0 = 1; b1 = 0; }
    else if (w == 2) { b0 = 0; b2 = 1; }
    else { b0 = 0; b2 = 0; }
  }

  unsigned plru_victim() const {
    if (b0 == 0) return (b1 == 0) ? 0U : 1U;
    return (b2 == 0) ? 2U : 3U;
  }
};

struct VictimEntry {
  std::uint32_t line = 0;
  bool dirty = false;
  std::uint8_t owner = 0;
  std::array<std::uint32_t, 4> words{};
};

struct WbbEntry {
  std::uint32_t line = 0;
  std::array<std::uint32_t, 4> words{};
  bool in_dram = false;
  std::uint32_t insert_cycle = 0;
};

struct MshrWaiter {
  std::uint8_t stream = 0;
  std::uint64_t rob_id = 0;
  std::uint8_t word_off = 0;
  bool is_upd = false;
  bool is_primary = false;
  std::uint32_t val = 0;
};

struct MshrEntry {
  bool valid = false;
  bool is_prefetch = false;
  bool has_upd = false;
  std::uint8_t owner = 0;
  std::uint32_t line = 0;
  std::uint32_t alloc_cycle = 0;
  bool dram_queued = false;
  bool dram_done = false;
  bool installed = false;
  std::uint32_t fill_cycle = 0;
  std::array<std::uint32_t, 4> words{};
  std::vector<MshrWaiter> waiters;
};

struct TrainRow {
  bool valid = false;
  std::uint8_t row_tag = 0;
  std::uint32_t last_line = 0;
  std::int32_t stride = 0;
  std::uint8_t conf = 0;
  std::uint64_t last_used = 0;
};

enum class DramReqType : std::uint8_t {
  MISS_FILL = 0,
  PREFETCH_FILL = 1,
  WRITEBACK = 2,
  STORE_S0 = 3,
  STORE_S1 = 4
};

struct DramReq {
  DramReqType type = DramReqType::MISS_FILL;
  std::uint32_t bank = 0;
  std::uint32_t row = 0;
  std::uint32_t line = 0;
  std::uint32_t word_addr = 0;
  std::uint32_t store_data = 0;
  std::array<std::uint32_t, 4> wb_words{};
  int mshr_idx = -1;
  std::uint32_t enqueue_cycle = 0;
  std::uint64_t seq = 0;
};

struct DramSlot {
  bool valid = false;
  bool cas_issued = false;
  std::uint32_t done_cycle = 0;
  std::array<std::uint32_t, 4> read_words{};
  DramReq req{};
};

struct BankState {
  bool row_open = false;
  std::uint32_t open_row = 0;
  std::uint32_t cmd_free = 0;
  std::uint32_t pre_allowed = 0;
  std::uint32_t last_active = 0;
  bool auto_precharging = false;
};

struct StreamFrontEnd {
  std::uint32_t row_base = 0;
  std::uint32_t num_rows = 0;
  std::uint32_t ent_base = 0;

  std::uint32_t cur_row = 0;
  bool in_row = false;
  std::uint8_t cur_mode = 0;
  std::uint32_t cur_dst = 0;
  std::uint32_t cur_ent_idx = 0;
  std::uint32_t cur_ent_rem = 0;

  std::deque<MicroOp> fifo;       // cap 8
  std::deque<RobEntry> rob;       // cap 8
  std::deque<StoreBufEntry> sbuf; // cap 4
  std::uint32_t acc = 0;
  std::uint32_t sbuf_next_drain = 0;
  bool fetch_done = false;
};

class CoreSim {
 public:
  std::array<std::uint8_t, 0x80000>& data_mem;
  const std::array<std::uint8_t, 0x8000>& csr0;
  const std::array<std::uint8_t, 0x8000>& csr1;
  const std::array<std::uint32_t, 6>& regs;

  std::array<StreamFrontEnd, 2> st{};
  std::vector<GatherEntry> gather;
  std::array<CacheSet, 32> cache{};
  std::deque<VictimEntry> vb;
  std::deque<WbbEntry> wbb;
  std::array<MshrEntry, 4> mshrs{};
  std::array<TrainRow, 8> train{};
  std::array<bool, 32> set_marks{};
  std::uint8_t pf_debt = 0;

  std::array<DramSlot, 8> dram_win{};
  std::array<BankState, 4> banks{};

  std::uint32_t cycle = 0;
  std::uint64_t next_rob_id = 1;
  std::uint64_t next_gather_seq = 1;
  std::uint64_t next_dram_seq = 1;
  std::uint64_t train_tick = 1;

  std::uint32_t cache_port_free = 0;
  bool has_recent_line = false;
  std::uint32_t recent_line = 0;
  std::array<std::uint32_t, 2> gather_starv{};
  std::uint8_t admit_rr = 0;
  std::uint8_t grant_rr = 0;
  std::uint8_t store_rr = 0;

  bool wbb_draining = false;

  // DRAM global bus / refresh state
  std::uint32_t dram_bus_free = 0;
  std::uint32_t dram_read_cas_allowed = 0;
  std::uint32_t dram_act_free = 0;
  std::uint32_t dram_cmd_free = 0;
  bool last_dram_was_write = false;
  std::uint32_t refresh_debt = 0;
  std::uint32_t refresh_busy_until = 0;
  std::uint32_t next_refresh_tick = 1024U;
  bool gather_used_port_this_cycle = false;
  std::uint32_t gather_line_this_cycle = 0xFFFFFFFFU;

  // Outputs
  std::array<std::uint32_t, 2> digest{};
  std::uint32_t total_retired = 0;
  std::uint32_t last_ckpt_cycle = 0;
  std::uint32_t next_ckpt = 128U;
  struct Ckpt { std::uint32_t delta, d0, d1; };
  std::vector<Ckpt> ckpts;

  // Tunable micro-params
  static constexpr std::uint32_t kGatherAgeThresh = 12U;
  static constexpr std::uint32_t kGatherStarvThresh = 2U;
  static constexpr std::uint32_t kCacheHitLat = 4U;
  static constexpr std::uint32_t kVbHitLat = 4U;
  static constexpr std::uint32_t kVbPortBusy = 2U;
  static constexpr std::uint32_t kUpdPortBusy = 2U;
  static constexpr std::uint32_t kDramTrp = 3U;
  static constexpr std::uint32_t kDramTrcd = 3U;
  static constexpr std::uint32_t kDramTrrd = 4U;
  static constexpr std::uint32_t kDramTwr = 3U;
  static constexpr std::uint32_t kDramTwtr = 2U;
  static constexpr std::uint32_t kDramReadBurst = 8U;
  static constexpr std::uint32_t kDramStoreBurst = 2U;
  static constexpr std::uint32_t kDramIdleClose = 30U;
  static constexpr std::uint32_t kDramAgeLimit = 16U;
  static constexpr std::uint32_t kDramStarvLimit = 44U;
  static constexpr std::uint32_t kDramTrefi = 1024U;
  static constexpr std::uint32_t kDramTrfc = 12U;

  CoreSim(std::array<std::uint8_t, 0x80000>& d,
          const std::array<std::uint8_t, 0x8000>& c0,
          const std::array<std::uint8_t, 0x8000>& c1,
          const std::array<std::uint32_t, 6>& r)
      : data_mem(d), csr0(c0), csr1(c1), regs(r) {
    for (unsigned s = 0; s < 2U; ++s) {
      st[s].row_base = regs[s * 3U + 0U];
      st[s].num_rows = regs[s * 3U + 1U];
      st[s].ent_base = regs[s * 3U + 2U];
      st[s].fetch_done = (st[s].num_rows == 0U);
    }
  }

  std::uint32_t read_mem_word(std::uint32_t word_addr) const {
    return load_le32(data_mem.data() + std::size_t(word_addr) * 4U);
  }

  void write_mem_word(std::uint32_t word_addr, std::uint32_t v) {
    store_le32(data_mem.data() + std::size_t(word_addr) * 4U, v);
  }

  std::array<std::uint32_t, 4> read_mem_line(std::uint32_t line) const {
    std::array<std::uint32_t, 4> w{};
    const std::uint32_t base = line << 2;
    for (std::uint32_t i = 0; i < 4U; ++i) w[i] = read_mem_word(base + i);
    return w;
  }

  void write_mem_line(std::uint32_t line, const std::array<std::uint32_t, 4>& w) {
    const std::uint32_t base = line << 2;
    for (std::uint32_t i = 0; i < 4U; ++i) write_mem_word(base + i, w[i]);
  }

  void read_csr_pair(unsigned s, std::uint32_t idx, std::uint32_t& lo, std::uint32_t& hi) const {
    const auto& mem = (s == 0U) ? csr0 : csr1;
    const std::size_t off = std::size_t(idx) * 8U;
    lo = load_le32(mem.data() + off);
    hi = load_le32(mem.data() + off + 4U);
  }

  int find_cache_way(std::uint32_t line) const {
    const auto& cs = cache[line_set(line)];
    const std::uint32_t tg = line_tag(line);
    for (int w = 0; w < 4; ++w) {
      if (cs.ways[w].valid && cs.ways[w].tag == tg) return w;
    }
    return -1;
  }

  int find_vb(std::uint32_t line) const {
    for (std::size_t i = 0; i < vb.size(); ++i) {
      if (vb[i].line == line) return int(i);
    }
    return -1;
  }

  int find_wbb(std::uint32_t line) const {
    for (std::size_t i = 0; i < wbb.size(); ++i) {
      if (wbb[i].line == line) return int(i);
    }
    return -1;
  }

  int find_mshr(std::uint32_t line) const {
    for (int i = 0; i < 4; ++i) {
      if (mshrs[i].valid && mshrs[i].line == line) return i;
    }
    return -1;
  }

  int free_mshr_slot() const {
    for (int i = 0; i < 4; ++i) {
      if (!mshrs[i].valid) return i;
    }
    return -1;
  }

  int active_mshr_count() const {
    int c = 0;
    for (int i = 0; i < 4; ++i) if (mshrs[i].valid) ++c;
    return c;
  }

  // Check if any store to `line` is pending in stream `s` ROB, store buffer, or DRAM queue/inflight
  bool has_older_rob_store_line(unsigned s, std::uint64_t my_rob_id, std::uint32_t line) const {
    for (const auto& r : st[s].rob) {
      if (r.id >= my_rob_id) break;
      const bool writes_dst = r.op.is_empty || (r.op.mode != 1U && r.op.is_last);
      if (writes_dst && (r.op.dst >> 2) == line) return true;
    }
    return false;
  }

  int free_dram_slot() const {
    for (int i = 0; i < 8; ++i) {
      if (!dram_win[i].valid) return i;
    }
    return -1;
  }

  std::size_t dram_win_count() const {
    std::size_t c = 0;
    for (int i = 0; i < 8; ++i) if (dram_win[i].valid) ++c;
    return c;
  }

  bool push_dram_req(const DramReq& req) {
    const int s = free_dram_slot();
    if (s < 0) return false;
    dram_win[s].valid = true;
    dram_win[s].cas_issued = false;
    dram_win[s].done_cycle = 0;
    dram_win[s].req = req;
    return true;
  }

  bool has_pending_store_line(unsigned s, std::uint32_t line, bool exclude_exact_word, std::uint32_t exact_addr) const {
    for (const auto& e : st[s].sbuf) {
      if ((e.addr >> 2) == line) {
        if (!exclude_exact_word || e.addr != exact_addr) return true;
      }
    }
    return false;
  }

  // Check if own store buffer has exact matching word (youngest first)
  bool forward_from_own_sbuf(unsigned s, std::uint32_t word_addr, std::uint32_t& out_val) const {
    for (auto it = st[s].sbuf.rbegin(); it != st[s].sbuf.rend(); ++it) {
      if (it->addr == word_addr) {
        out_val = it->data;
        return true;
      }
    }
    return false;
  }

  void complete_rob(unsigned s, std::uint64_t rob_id, std::uint32_t word_val, std::uint32_t ready_c) {
    for (auto& r : st[s].rob) {
      if (r.id == rob_id) {
        r.loaded_word = word_val;
        r.data_ready = true;
        r.ready_cycle = ready_c;
        return;
      }
    }
  }

  void push_to_vb_or_wbb(const VictimEntry& ve) {
    if (vb.size() >= 4U) {
      VictimEntry oldest = vb.front();
      vb.pop_front();
      if (oldest.dirty) {
        WbbEntry we{};
        we.line = oldest.line;
        we.words = oldest.words;
        we.in_dram = false;
        we.insert_cycle = cycle;
        wbb.push_back(we);
        if (wbb.size() >= 4U) wbb_draining = true;
      }
    }
    vb.push_back(ve);
  }

  void install_line_in_cache(std::uint32_t line, const std::array<std::uint32_t, 4>& words,
                             bool dirty, std::uint8_t owner, bool& did_evict) {
    did_evict = false;
    auto& cs = cache[line_set(line)];
    const std::uint32_t tg = line_tag(line);
    // Check if already present
    for (unsigned w = 0; w < 4U; ++w) {
      if (cs.ways[w].valid && cs.ways[w].tag == tg) {
        cs.ways[w].words = words;
        cs.ways[w].dirty = cs.ways[w].dirty || dirty;
        cs.ways[w].owner = owner;
        cs.touch(w);
        return;
      }
    }
    int slot = -1;
    for (int w = 0; w < 4; ++w) {
      if (!cs.ways[w].valid) { slot = w; break; }
    }
    if (slot < 0) {
      did_evict = true;
      slot = int(cs.plru_victim());
      const auto& old = cs.ways[slot];
      VictimEntry ve{};
      ve.line = (old.tag << 5) | line_set(line);
      ve.dirty = old.dirty;
      ve.owner = old.owner;
      ve.words = old.words;
      push_to_vb_or_wbb(ve);
    }
    cs.ways[slot].valid = true;
    cs.ways[slot].dirty = dirty;
    cs.ways[slot].owner = owner;
    cs.ways[slot].tag = tg;
    cs.ways[slot].words = words;
    cs.touch(unsigned(slot));
  }

  void train_stride_on_miss(std::uint8_t row_tag, std::uint32_t line, std::uint8_t owner) {
    int idx = -1;
    for (int i = 0; i < 8; ++i) {
      if (train[i].valid && train[i].row_tag == row_tag) { idx = i; break; }
    }
    if (idx < 0) {
      // Find invalid or LRU
      int victim = 0;
      for (int i = 0; i < 8; ++i) {
        if (!train[i].valid) { victim = i; break; }
        if (train[i].last_used < train[victim].last_used) victim = i;
      }
      train[victim].valid = true;
      train[victim].row_tag = row_tag;
      train[victim].last_line = line;
      train[victim].stride = 0;
      train[victim].conf = 0;
      train[victim].last_used = train_tick++;
      return;
    }

    auto& tr = train[idx];
    const std::int32_t delta = std::int32_t(line) - std::int32_t(tr.last_line);
    tr.last_line = line;
    tr.last_used = train_tick++;
    if (delta >= -8 && delta <= 7 && delta != 0) {
      if (tr.conf >= 1 && delta == tr.stride) {
        tr.conf = 2;
        const std::int32_t target = std::int32_t(line) + delta;
        if (target >= 0 && target < 0x8000) {
          const std::uint32_t pf_line = std::uint32_t(target);
          // Check not in cache, vb, wbb, mshr, and MSHR available
          if (find_cache_way(pf_line) < 0 && find_vb(pf_line) < 0 &&
              find_wbb(pf_line) < 0 && find_mshr(pf_line) < 0) {
            const int ms = free_mshr_slot();
            if (ms >= 0 && free_dram_slot() >= 0) {
              mshrs[ms].valid = true;
              mshrs[ms].is_prefetch = true;
              mshrs[ms].has_upd = false;
              mshrs[ms].owner = owner;
              mshrs[ms].line = pf_line;
              mshrs[ms].alloc_cycle = cycle;
              mshrs[ms].dram_queued = false;
              mshrs[ms].dram_done = false;
              mshrs[ms].installed = false;
              mshrs[ms].waiters.clear();
            }
          }
        }
      } else {
        tr.stride = delta;
        tr.conf = 1;
      }
    } else {
      tr.stride = 0;
      tr.conf = 0;
    }
  }

  void update_cache_or_vb_on_store(std::uint32_t word_addr, std::uint32_t val) {
    const std::uint32_t line = word_addr >> 2;
    const std::uint32_t woff = word_addr & 3U;
    const int cw = find_cache_way(line);
    if (cw >= 0) {
      cache[line_set(line)].ways[cw].words[woff] = val;
    }
    const int vi = find_vb(line);
    if (vi >= 0) {
      vb[vi].words[woff] = val;
    }
    const int wi = find_wbb(line);
    if (wi >= 0) {
      wbb[wi].words[woff] = val;
    }
  }

  void step_dram_completions() {
    for (int i = 0; i < 8; ++i) {
      auto& sl = dram_win[i];
      if (!sl.valid || !sl.cas_issued || cycle < sl.done_cycle) continue;
      const DramReq req = sl.req;
      sl.valid = false;
      sl.cas_issued = false;
      if (req.type == DramReqType::MISS_FILL || req.type == DramReqType::PREFETCH_FILL) {
        if (req.mshr_idx >= 0 && mshrs[req.mshr_idx].valid) {
          auto& m = mshrs[req.mshr_idx];
          m.words = sl.read_words;
          m.dram_done = true;
          m.fill_cycle = cycle;
        }
      } else if (req.type == DramReqType::WRITEBACK) {
        write_mem_line(req.line, req.wb_words);
        for (auto wit = wbb.begin(); wit != wbb.end(); ++wit) {
          if (wit->line == req.line && wit->in_dram) {
            wbb.erase(wit);
            break;
          }
        }
        if (wbb.size() <= 2U) wbb_draining = false;
      } else {
        // Store S0 / S1
        write_mem_word(req.word_addr, req.store_data);
        update_cache_or_vb_on_store(req.word_addr, req.store_data);
      }
    }
  }

  void step_mshr_fills() {
    for (int i = 0; i < 4; ++i) {
      auto& m = mshrs[i];
      if (!m.valid || !m.dram_done) continue;
      if (cycle < m.fill_cycle) continue;
      if (!m.installed) {
        // Cannot evict dirty into full WBB!
        if (wbb.size() >= 4U && vb.size() >= 4U && vb.front().dirty) continue;

        bool dirty = false;
        std::array<std::uint32_t, 4> words = m.words;
        bool will_evict = false;
        {
          const auto& cs = cache[line_set(m.line)];
          if (find_cache_way(m.line) < 0) {
            bool has_empty = false;
            for (int w = 0; w < 4; ++w) if (!cs.ways[w].valid) has_empty = true;
            if (!has_empty) will_evict = true;
          }
        }
        const std::uint32_t extra_ev = will_evict ? 1U : 0U;

        // Wake primary waiter(s) (including a same-cycle coalesced pair) on fill cycle, install line into cache
        while (!m.waiters.empty() && m.waiters.front().is_primary) {
          const auto wt0 = m.waiters.front();
          if (wt0.is_upd) {
            words[wt0.word_off] += wt0.val;
            dirty = true;
            complete_rob(wt0.stream, wt0.rob_id, words[wt0.word_off], cycle + 1U + extra_ev);
          } else {
            complete_rob(wt0.stream, wt0.rob_id, words[wt0.word_off], cycle + 1U + extra_ev);
          }
          m.waiters.erase(m.waiters.begin());
        }
        bool did_evict = false;
        install_line_in_cache(m.line, words, dirty, m.owner, did_evict);
        m.words = words;
        m.installed = true;
        cache_port_free = std::max(cache_port_free, cycle + 1U + extra_ev);
        if (m.waiters.empty()) {
          m.valid = false;
        }
      }
    }
  }

  void step_mshr_drain_waiters() {
    // Merged waiters (waiter 1..3) wake when Gather did not access this line on the cache port!
    for (int i = 0; i < 4; ++i) {
      auto& m = mshrs[i];
      if (!m.valid || !m.installed || m.waiters.empty()) continue;
      if (cycle < m.fill_cycle + 1U) continue;
      if (gather_used_port_this_cycle && gather_line_this_cycle == m.line) continue;
      for (const auto& wt : m.waiters) {
        complete_rob(wt.stream, wt.rob_id, m.words[wt.word_off], cycle + 1U);
      }
      m.waiters.clear();
      m.valid = false;
      break;
    }
  }

  void step_dram_enqueue() {
    // Enqueue from 4 clients into 8-entry DRAM request window
    auto can_push = [&]() { return free_dram_slot() >= 0; };

    // 1. Urgent WBB drain
    if (wbb_draining) {
      for (auto& we : wbb) {
        if (!can_push()) break;
        if (!we.in_dram) {
          we.in_dram = true;
          DramReq req{};
          req.type = DramReqType::WRITEBACK;
          req.bank = line_bank(we.line);
          req.row = line_row(we.line);
          req.line = we.line;
          req.wb_words = we.words;
          req.enqueue_cycle = cycle;
          req.seq = next_dram_seq++;
          push_dram_req(req);
        }
      }
    }

    // 2. MSHR demand misses first, then prefetches (after 3-cycle miss pipeline delay!)
    for (int pass = 0; pass < 2; ++pass) {
      for (int i = 0; i < 4; ++i) {
        if (!can_push()) break;
        auto& m = mshrs[i];
        if (!m.valid || m.dram_queued) continue;
        if (cycle < m.alloc_cycle + 3U) continue;
        if ((pass == 0) == m.is_prefetch) continue;
        m.dram_queued = true;
        DramReq req{};
        req.type = m.is_prefetch ? DramReqType::PREFETCH_FILL : DramReqType::MISS_FILL;
        req.bank = line_bank(m.line);
        req.row = line_row(m.line);
        req.line = m.line;
        req.mshr_idx = i;
        req.enqueue_cycle = cycle;
        req.seq = next_dram_seq++;
        push_dram_req(req);
      }
    }

    // 3. Store buffers S0 / S1
    for (int k = 0; k < 2; ++k) {
      if (!can_push()) break;
      const unsigned s = (store_rr + unsigned(k)) & 1U;
      if (!st[s].sbuf.empty() && cycle >= st[s].sbuf_next_drain) {
        const auto& front = st[s].sbuf.front();
        if (cycle >= front.insert_cycle + 2U) {
          DramReq req{};
          req.type = (s == 0U) ? DramReqType::STORE_S0 : DramReqType::STORE_S1;
          req.bank = addr_bank(front.addr);
          req.row = addr_row(front.addr);
          req.line = front.addr >> 2;
          req.word_addr = front.addr;
          req.store_data = front.data;
          req.enqueue_cycle = cycle;
          req.seq = next_dram_seq++;
          push_dram_req(req);
          st[s].sbuf.pop_front();
          st[s].sbuf_next_drain = cycle + 2U;
          store_rr = std::uint8_t(1U - s);
          break;
        }
      }
    }

    // 4. Lazy/background WBB drain when dram_win has room
    if (!wbb_draining && dram_win_count() < 6U) {
      for (auto& we : wbb) {
        if (!can_push()) break;
        if (!we.in_dram && cycle >= we.insert_cycle + 1U) {
          we.in_dram = true;
          DramReq req{};
          req.type = DramReqType::WRITEBACK;
          req.bank = line_bank(we.line);
          req.row = line_row(we.line);
          req.line = we.line;
          req.wb_words = we.words;
          req.enqueue_cycle = cycle;
          req.seq = next_dram_seq++;
          push_dram_req(req);
          break;
        }
      }
    }
  }

  void step_dram_scheduler() {
    // 1. Refresh tick every 1024 cycles
    if (cycle >= next_refresh_tick) {
      ++refresh_debt;
      next_refresh_tick += kDramTrefi;
    }

    // 2. Bank idle auto-close (after 32 idle cycles)
    for (unsigned b = 0; b < 4U; ++b) {
      auto& bk = banks[b];
      if (bk.auto_precharging && cycle >= bk.cmd_free) {
        bk.auto_precharging = false;
        bk.row_open = false;
      }
      if (bk.row_open && !bk.auto_precharging && cycle >= bk.cmd_free &&
          cycle >= bk.pre_allowed && cycle >= bk.last_active + kDramIdleClose) {
        bool bank_has_req = false;
        for (int i = 0; i < 8; ++i) {
          if (dram_win[i].valid && !dram_win[i].cas_issued && dram_win[i].req.bank == b) {
            bank_has_req = true;
            break;
          }
        }
        if (!bank_has_req) {
          bk.auto_precharging = true;
          bk.cmd_free = cycle + kDramTrp;
        }
      }
    }

    // 3. Check refresh execution
    if (cycle < refresh_busy_until) return;

    bool any_valid = false;
    bool any_inflight = false;
    for (int i = 0; i < 8; ++i) {
      if (dram_win[i].valid) {
        any_valid = true;
        if (dram_win[i].cas_issued) any_inflight = true;
      }
    }
    const bool all_banks_free = [&]() {
      for (unsigned b = 0; b < 4U; ++b) {
        if (cycle < banks[b].cmd_free || cycle < banks[b].pre_allowed) return false;
      }
      return true;
    }();

    if (refresh_debt >= 2U) {
      if (any_inflight || cycle < dram_bus_free || !all_banks_free) return;
      bool any_open = false;
      for (unsigned b = 0; b < 4U; ++b) {
        if (banks[b].row_open) {
          any_open = true;
          banks[b].row_open = false;
        }
      }
      const std::uint32_t pre_cost = any_open ? kDramTrp : 0U;
      refresh_busy_until = cycle + pre_cost + kDramTrfc;
      --refresh_debt;
      return;
    } else if (refresh_debt == 1U && !any_valid && cycle >= dram_bus_free && all_banks_free) {
      bool any_open = false;
      for (unsigned b = 0; b < 4U; ++b) {
        if (banks[b].row_open) {
          any_open = true;
          banks[b].row_open = false;
        }
      }
      const std::uint32_t pre_cost = any_open ? kDramTrp : 0U;
      refresh_busy_until = cycle + pre_cost + kDramTrfc;
      --refresh_debt;
      return;
    }

    // 4. Separate PRE / ACT / CAS command issue across the 8-slot dram_win[0..7]
    // Each cycle, pick best eligible command per bank (up to 1 CAS on data bus, 1 ACT respecting tRRD)
    // First select best target request for each bank (re-arbitrating every command!)
    int chosen_slot[4] = {-1, -1, -1, -1};
    auto is_read = [](DramReqType t) {
      return t == DramReqType::MISS_FILL || t == DramReqType::PREFETCH_FILL;
    };

    for (unsigned b = 0; b < 4U; ++b) {
      const auto& bk = banks[b];
      if (cycle < bk.cmd_free) continue;
      // Score: (client_prio, aged_or_hit_rank, slot_index)
      // Tier 0: aged out (cycle - enqueue_cycle >= kDramAgeLimit) -> beats row-hit! Tie-break: slot_index!
      // Tier 1: open-row hit! Tie-break: slot_index!
      // Tier 2: closed / conflict! Tie-break: slot_index!
      int best_i = -1;
      std::tuple<int, int, int> best_sc{99, 99, 99};
      for (int i = 0; i < 8; ++i) {
        if (!dram_win[i].valid || dram_win[i].cas_issued) continue;
        const auto& q = dram_win[i].req;
        if (q.bank != b) continue;
        // Same-line RAW hazard: do not issue read ahead of an older pending store to the same line
        if (is_read(q.type)) {
          bool raw_block = false;
          for (int j = 0; j < 8; ++j) {
            if (!dram_win[j].valid) continue;
            const auto jt = dram_win[j].req.type;
            if ((jt == DramReqType::STORE_S0 || jt == DramReqType::STORE_S1 || jt == DramReqType::WRITEBACK) &&
                dram_win[j].req.line == q.line && dram_win[j].req.seq < q.seq) {
              raw_block = true;
              break;
            }
          }
          if (raw_block) continue;
        }
        const bool starv = (cycle >= q.enqueue_cycle + kDramStarvLimit);
        const bool aged = (cycle >= q.enqueue_cycle + kDramAgeLimit);
        const bool row_hit = bk.row_open && !bk.auto_precharging && (bk.open_row == q.row);
        int prio = 0;
        if (wbb_draining && q.type == DramReqType::WRITEBACK) prio = 0;
        else if (q.type == DramReqType::PREFETCH_FILL) prio = 1;
        else prio = 0;
        int tier = starv ? 0 : ((row_hit || aged) ? 1 : 2);
        std::tuple<int, int, int> sc{prio, tier, i};
        if (best_i < 0 || sc < best_sc) {
          best_i = i;
          best_sc = sc;
        }
      }
      chosen_slot[b] = best_i;
    }

    // Issue CAS first (at most 1 CAS per cycle, needs dram_bus_free), preferring aged then lowest slot!
    if (cycle >= dram_bus_free) {
      int cas_b = -1;
      std::tuple<int, int, int> cas_sc{99, 99, 99};
      for (unsigned b = 0; b < 4U; ++b) {
        const int i = chosen_slot[b];
        if (i < 0) continue;
        const auto& bk = banks[b];
        const auto& q = dram_win[i].req;
        if (!(bk.row_open && !bk.auto_precharging && bk.open_row == q.row)) continue;
        if (is_read(q.type) && cycle < dram_read_cas_allowed) continue;
        const bool starv = (cycle >= q.enqueue_cycle + kDramStarvLimit);
        const int prio = (q.type == DramReqType::PREFETCH_FILL) ? 1 : 0;
        std::tuple<int, int, int> sc{prio, starv ? 0 : 1, i};
        if (cas_b < 0 || sc < cas_sc) {
          cas_b = int(b);
          cas_sc = sc;
        }
      }
      if (cas_b >= 0) {
        const int i = chosen_slot[cas_b];
        auto& sl = dram_win[i];
        auto& bk = banks[cas_b];
        const auto& req = sl.req;
        sl.cas_issued = true;
        if (req.type == DramReqType::MISS_FILL || req.type == DramReqType::PREFETCH_FILL) {
          sl.read_words = read_mem_line(req.line);
          sl.done_cycle = cycle + 12U;
          bk.cmd_free = cycle + kDramReadBurst;
          bk.pre_allowed = cycle + kDramReadBurst;
          bk.last_active = cycle + kDramReadBurst;
          dram_bus_free = cycle + kDramReadBurst;
        } else if (req.type == DramReqType::WRITEBACK) {
          sl.done_cycle = cycle + kDramReadBurst;
          bk.cmd_free = cycle + kDramReadBurst;
          bk.pre_allowed = cycle + kDramReadBurst + kDramTwr;
          bk.last_active = cycle + kDramReadBurst;
          dram_bus_free = cycle + kDramReadBurst;
          dram_read_cas_allowed = cycle + kDramReadBurst + kDramTwtr;
        } else {
          // Single-word store
          sl.done_cycle = cycle + kDramStoreBurst;
          bk.cmd_free = cycle + kDramStoreBurst;
          bk.pre_allowed = cycle + kDramStoreBurst + kDramTwr;
          bk.last_active = cycle + kDramStoreBurst;
          dram_bus_free = cycle + kDramStoreBurst;
          dram_read_cas_allowed = cycle + kDramStoreBurst + kDramTwtr;
        }
        last_dram_was_write = !is_read(req.type);
        chosen_slot[cas_b] = -1;
      }
    }

    // Issue ACT (at most 1 ACT per cycle respecting tRRD = 4!)
    if (cycle >= dram_act_free) {
      int act_b = -1;
      int act_slot = 99;
      for (unsigned b = 0; b < 4U; ++b) {
        const int i = chosen_slot[b];
        if (i < 0) continue;
        const auto& bk = banks[b];
        if (bk.row_open || bk.auto_precharging) continue;
        if (act_b < 0 || i < act_slot) {
          act_b = int(b);
          act_slot = i;
        }
      }
      if (act_b >= 0) {
        const int i = chosen_slot[act_b];
        auto& bk = banks[act_b];
        bk.row_open = true;
        bk.open_row = dram_win[i].req.row;
        bk.cmd_free = cycle + kDramTrcd;
        bk.last_active = cycle + kDramTrcd;
        dram_act_free = cycle + kDramTrrd;
        chosen_slot[act_b] = -1;
      }
    }

    // Issue PRE for banks with row conflicts (when cycle >= pre_allowed!)
    for (unsigned b = 0; b < 4U; ++b) {
      const int i = chosen_slot[b];
      if (i < 0) continue;
      auto& bk = banks[b];
      if (!bk.row_open || bk.auto_precharging) continue;
      if (bk.open_row == dram_win[i].req.row) continue;
      if (cycle < bk.pre_allowed) continue;
      bk.row_open = false;
      bk.cmd_free = cycle + kDramTrp;
    }
  }

  void step_gather_grant() {
    gather_used_port_this_cycle = false;
    if (gather.empty() || cycle < cache_port_free) return;

    auto is_eligible = [&](const GatherEntry& e) -> bool {
      // Same-stream older unretired store in ROB to same line must retire into sbuf first!
      if (has_older_rob_store_line(e.stream, e.rob_id, e.line)) return false;
      // Snoop check: other stream pending store to same line blocks!
      const unsigned other = 1U - e.stream;
      if (has_pending_store_line(other, e.line, false, 0U)) return false;
      // Same stream pending store to same line:
      if (e.is_upd) {
        if (has_pending_store_line(e.stream, e.line, false, 0U)) return false;
      } else {
        std::uint32_t fwd = 0;
        if (forward_from_own_sbuf(e.stream, e.addr, fwd)) return true;
        if (has_pending_store_line(e.stream, e.line, true, e.addr)) return false;
      }

      // If cache hit, VB hit, or WBB hit -> always eligible!
      if (find_cache_way(e.line) >= 0) return true;
      if (find_vb(e.line) >= 0) return true;
      if (find_wbb(e.line) >= 0) return true;

      // Miss -> needs matching MSHR with < 4 waiters (and no UPD) or free MSHR!
      const int mi = find_mshr(e.line);
      if (mi >= 0) {
        if (e.is_upd || mshrs[mi].has_upd) return false;
        return mshrs[mi].waiters.size() < 4U;
      }
      return free_mshr_slot() >= 0;
    };

    std::vector<std::size_t> elig;
    for (std::size_t i = 0; i < gather.size(); ++i) {
      if (is_eligible(gather[i])) elig.push_back(i);
    }
    if (elig.empty()) return;

    bool has_s[2] = {false, false};
    for (const auto& e : gather) has_s[e.stream] = true;

    auto pick_best = [&]() -> std::size_t {
      // 1. Age override >= 12
      std::size_t best = elig[0];
      bool found = false;
      for (auto idx : elig) {
        if (cycle - gather[idx].admit_cycle >= kGatherAgeThresh) {
          if (!found || gather[idx].seq < gather[best].seq) { best = idx; found = true; }
        }
      }
      if (found) return best;

      // 2. Starvation override >= kGatherStarvThresh
      for (auto idx : elig) {
        const auto s = gather[idx].stream;
        if (gather_starv[s] >= kGatherStarvThresh) {
          if (!found || gather_starv[s] > gather_starv[gather[best].stream] ||
              (gather_starv[s] == gather_starv[gather[best].stream] && gather[idx].seq < gather[best].seq)) {
            best = idx;
            found = true;
          }
        }
      }
      if (found) return best;

      // 3. Cache hit (or own SB forward) first! Prefer recent_line, then oldest
      for (auto idx : elig) {
        const auto& e = gather[idx];
        std::uint32_t dummy = 0;
        const bool is_fast = (!e.is_upd && forward_from_own_sbuf(e.stream, e.addr, dummy)) ||
                             (find_cache_way(e.line) >= 0);
        if (is_fast) {
          const bool rec = has_recent_line && (e.line == recent_line);
          if (!found) { best = idx; found = true; }
          else {
            const bool best_rec = has_recent_line && (gather[best].line == recent_line);
            if ((rec && !best_rec) || (rec == best_rec && e.seq < gather[best].seq)) best = idx;
          }
        }
      }
      if (found) return best;

      // 4. Recent line
      if (has_recent_line) {
        for (auto idx : elig) {
          if (gather[idx].line == recent_line) {
            if (!found || gather[idx].seq < gather[best].seq) { best = idx; found = true; }
          }
        }
        if (found) return best;
      }

      // 5. Oldest arrival
      for (auto idx : elig) {
        if (gather[idx].seq < gather[best].seq) best = idx;
      }
      return best;
    };

    const std::size_t chosen_idx = pick_best();
    const GatherEntry ge = gather[chosen_idx];
    gather.erase(gather.begin() + std::ptrdiff_t(chosen_idx));

    // Check cross-stream line coalescing (for non-UPD reads matching same line!)
    bool has_coal = false;
    GatherEntry ge2{};
    if (!ge.is_upd) {
      for (std::size_t i = 0; i < gather.size(); ++i) {
        if (gather[i].stream != ge.stream && !gather[i].is_upd &&
            gather[i].line == ge.line && is_eligible(gather[i])) {
          ge2 = gather[i];
          gather.erase(gather.begin() + std::ptrdiff_t(i));
          has_coal = true;
          break;
        }
      }
    }

    has_recent_line = true;
    recent_line = ge.line;
    if (has_coal) {
      gather_starv[0] = 0;
      gather_starv[1] = 0;
    } else {
      gather_starv[ge.stream] = 0;
      const unsigned other = 1U - ge.stream;
      if (has_s[other]) gather_starv[other]++;
    }

    auto serve_one = [&](const GatherEntry& e, bool is_primary) {
      // 1. Own store buffer forwarding
      std::uint32_t fwd = 0;
      if (!e.is_upd && forward_from_own_sbuf(e.stream, e.addr, fwd)) {
        complete_rob(e.stream, e.rob_id, fwd, cycle + 1U);
        if (is_primary) cache_port_free = cycle + 1U;
        return;
      }
      // 2. Vector Cache hit
      const int cw = find_cache_way(e.line);
      if (cw >= 0) {
        auto& cs = cache[line_set(e.line)];
        auto& way = cs.ways[cw];
        cs.touch(unsigned(cw));
        if (e.is_upd) {
          way.words[e.word_off] += e.val;
          way.dirty = true;
          complete_rob(e.stream, e.rob_id, way.words[e.word_off], cycle + kCacheHitLat);
          if (is_primary) cache_port_free = cycle + kUpdPortBusy;
        } else {
          complete_rob(e.stream, e.rob_id, way.words[e.word_off], cycle + kCacheHitLat);
          if (is_primary) cache_port_free = cycle + 1U;
        }
        return;
      }
      // 3. Victim Buffer hit (swaps with PLRU victim!)
      const int vi = find_vb(e.line);
      if (vi >= 0) {
        VictimEntry ve = vb[vi];
        vb.erase(vb.begin() + vi);
        auto& cs = cache[line_set(e.line)];
        const unsigned vic_w = cs.plru_victim();
        const auto old_way = cs.ways[vic_w];
        if (old_way.valid) {
          VictimEntry ev{};
          ev.line = (old_way.tag << 5) | line_set(e.line);
          ev.dirty = old_way.dirty;
          ev.owner = old_way.owner;
          ev.words = old_way.words;
          push_to_vb_or_wbb(ev);
        }
        cs.ways[vic_w].valid = true;
        cs.ways[vic_w].dirty = ve.dirty || e.is_upd;
        cs.ways[vic_w].owner = ve.owner;
        cs.ways[vic_w].tag = line_tag(e.line);
        cs.ways[vic_w].words = ve.words;
        if (e.is_upd) {
          cs.ways[vic_w].words[e.word_off] += e.val;
        }
        cs.touch(vic_w);
        complete_rob(e.stream, e.rob_id, cs.ways[vic_w].words[e.word_off], cycle + kVbHitLat);
        if (is_primary) cache_port_free = cycle + kVbPortBusy;
        return;
      }
      // 4. WBB hit (forwards directly!)
      const int wi = find_wbb(e.line);
      if (wi >= 0) {
        if (e.is_upd) {
          wbb[wi].words[e.word_off] += e.val;
          complete_rob(e.stream, e.rob_id, wbb[wi].words[e.word_off], cycle + kCacheHitLat);
          if (is_primary) cache_port_free = cycle + kUpdPortBusy;
        } else {
          complete_rob(e.stream, e.rob_id, wbb[wi].words[e.word_off], cycle + kCacheHitLat);
          if (is_primary) cache_port_free = cycle + 1U;
        }
        return;
      }
      // 5. Miss -> MSHR merge or allocate
      int mi = find_mshr(e.line);
      if (mi >= 0) {
        const bool coal_primary = mshrs[mi].waiters.empty() ||
                                  (!is_primary && mshrs[mi].alloc_cycle == cycle);
        mshrs[mi].is_prefetch = false;
        mshrs[mi].waiters.push_back(MshrWaiter{e.stream, e.rob_id, e.word_off, e.is_upd, coal_primary, e.val});
        if (is_primary) cache_port_free = cycle + 1U;
      } else {
        mi = free_mshr_slot();
        auto& m = mshrs[mi];
        m.valid = true;
        m.is_prefetch = false;
        m.has_upd = e.is_upd;
        m.owner = e.stream;
        m.line = e.line;
        m.alloc_cycle = cycle;
        m.dram_queued = false;
        m.dram_done = false;
        m.installed = false;
        m.waiters.clear();
        m.waiters.push_back(MshrWaiter{e.stream, e.rob_id, e.word_off, e.is_upd, true, e.val});
        if (is_primary) cache_port_free = cycle + 1U;
        train_stride_on_miss(e.row_tag, e.line, e.stream);
      }
    };

    serve_one(ge, true);
    if (has_coal) serve_one(ge2, false);
    gather_used_port_this_cycle = true;
    gather_line_this_cycle = ge.line;
  }

  void step_dispatch() {
    // Check which streams want to dispatch from CSR FIFO -> ROB (+ Gather if needed)
    bool wants_gather[2] = {false, false};
    for (unsigned s = 0; s < 2U; ++s) {
      if (st[s].fifo.empty() || st[s].rob.size() >= 8U) continue;
      const auto& op = st[s].fifo.front();
      const bool needs_gather = (!op.is_empty && op.val != 0U && op.mode != 2U);
      if (!needs_gather) {
        RobEntry re{};
        re.id = next_rob_id++;
        re.op = op;
        re.data_ready = true;
        re.ready_cycle = cycle + 2U;
        st[s].rob.push_back(re);
        st[s].fifo.pop_front();
      } else {
        wants_gather[s] = true;
      }
    }

    const std::size_t free_slots = (gather.size() < 8U) ? (8U - gather.size()) : 0U;
    auto admit_stream = [&](unsigned s) {
      const auto op = st[s].fifo.front();
      st[s].fifo.pop_front();
      RobEntry re{};
      re.id = next_rob_id++;
      re.op = op;
      re.data_ready = false;
      st[s].rob.push_back(re);

      GatherEntry ge{};
      ge.stream = std::uint8_t(s);
      ge.rob_id = re.id;
      ge.addr = op.operand & 0x1FFFFU;
      ge.line = ge.addr >> 2;
      ge.word_off = std::uint8_t(ge.addr & 3U);
      ge.is_upd = (op.mode == 1U);
      ge.val = op.val;
      ge.row_tag = op.row_tag;
      ge.admit_cycle = cycle;
      ge.seq = next_gather_seq++;
      gather.push_back(ge);
    };

    if (wants_gather[0] && wants_gather[1]) {
      if (free_slots >= 2U) {
        admit_stream(0U);
        admit_stream(1U);
      } else if (free_slots == 1U) {
        admit_stream(admit_rr);
        admit_rr ^= 1U;
      }
    } else if (wants_gather[0] && free_slots >= 1U) {
      admit_stream(0U);
    } else if (wants_gather[1] && free_slots >= 1U) {
      admit_stream(1U);
    }
  }

  void step_retire() {
    for (unsigned s = 0; s < 2U; ++s) {
      auto& fe = st[s];
      if (fe.rob.empty()) continue;
      auto& head = fe.rob.front();
      if (!head.data_ready || cycle < head.ready_cycle) continue;

      const auto& op = head.op;
      if (op.is_empty) {
        if (fe.sbuf.size() >= 4U) continue;
        fe.sbuf.push_back(StoreBufEntry{op.dst, 0U, cycle});
        digest[s] = rotl32(digest[s]) ^ 0U;
        fe.acc = 0U;
        fe.rob.pop_front();
        ++total_retired;
        continue;
      }

      if (op.val == 0U) {
        if (op.mode == 1U) {
          digest[s] = rotl32(digest[s]) ^ 0U;
          fe.rob.pop_front();
          ++total_retired;
        } else if (op.is_last) {
          if (fe.sbuf.size() >= 4U) continue;
          const std::uint32_t res = fe.acc;
          fe.sbuf.push_back(StoreBufEntry{op.dst, res, cycle});
          digest[s] = rotl32(digest[s]) ^ res;
          fe.acc = 0U;
          fe.rob.pop_front();
          ++total_retired;
        } else {
          digest[s] = rotl32(digest[s]) ^ 0U;
          fe.rob.pop_front();
          ++total_retired;
        }
        continue;
      }

      // Nonzero val
      if (op.mode == 1U) {
        // UPD: atomic RMW already computed!
        digest[s] = rotl32(digest[s]) ^ head.loaded_word;
        fe.rob.pop_front();
        ++total_retired;
        continue;
      }

      // SPMV or CONST_MAC with val != 0
      if (!head.exec_started) {
        head.exec_started = true;
        head.exec_rem = mul_cycles(op.val);
        head.finalize_pending = op.is_last;
      }
      if (head.exec_rem > 1U) {
        --head.exec_rem;
        continue;
      }
      if (head.exec_rem == 1U) {
        const std::uint32_t rhs = (op.mode == 2U) ? sext17(op.operand) : head.loaded_word;
        const std::uint32_t prod = op.val * rhs;
        fe.acc += prod;
        head.exec_rem = 0U;
        if (head.finalize_pending) {
          // Row-final nonzero takes +1 cycle before pushing store & retiring!
          continue;
        }
        digest[s] = rotl32(digest[s]) ^ prod;
        fe.rob.pop_front();
        ++total_retired;
        continue;
      }
      // exec_rem == 0 && finalize_pending == true
      if (fe.sbuf.size() >= 4U) continue;
      const std::uint32_t res = fe.acc;
      fe.sbuf.push_back(StoreBufEntry{op.dst, res, cycle});
      digest[s] = rotl32(digest[s]) ^ res;
      fe.acc = 0U;
      fe.rob.pop_front();
      ++total_retired;
    }

    while (total_retired >= next_ckpt) {
      ckpts.push_back(Ckpt{cycle - last_ckpt_cycle, digest[0], digest[1]});
      last_ckpt_cycle = cycle;
      next_ckpt += 128U;
    }
  }

  void step_csr_fetch() {
    for (unsigned s = 0; s < 2U; ++s) {
      auto& fe = st[s];
      if (fe.fetch_done) continue;
      if (!fe.in_row) {
        if (fe.cur_row >= fe.num_rows) {
          fe.fetch_done = true;
          continue;
        }
        std::uint32_t lo = 0, hi = 0;
        read_csr_pair(s, fe.row_base + fe.cur_row, lo, hi);
        const std::uint8_t mode = std::uint8_t((lo >> 17) & 3U);
        const std::uint32_t dst = lo & 0x1FFFFU;
        const std::uint32_t ent_off = (hi >> 16) & 0xFFFFU;
        const std::uint32_t nnz = hi & 0xFFFFU;
        if (nnz == 0U) {
          if (fe.fifo.size() >= 8U) continue;
          MicroOp op{};
          op.mode = mode;
          op.is_empty = true;
          op.is_last = true;
          op.dst = dst;
          fe.fifo.push_back(op);
          ++fe.cur_row;
          if (fe.cur_row >= fe.num_rows) fe.fetch_done = true;
        } else {
          fe.in_row = true;
          fe.cur_mode = mode;
          fe.cur_dst = dst;
          fe.cur_ent_idx = fe.ent_base + ent_off;
          fe.cur_ent_rem = nnz;
        }
      } else {
        if (fe.fifo.size() >= 8U) continue;
        std::uint32_t lo = 0, hi = 0;
        read_csr_pair(s, fe.cur_ent_idx, lo, hi);
        MicroOp op{};
        op.mode = fe.cur_mode;
        op.is_empty = false;
        op.is_last = (fe.cur_ent_rem == 1U);
        op.dst = fe.cur_dst;
        op.operand = lo & 0x1FFFFU;
        op.row_tag = std::uint8_t((lo >> 17) & 0x1FU);
        op.val = hi;
        fe.fifo.push_back(op);
        ++fe.cur_ent_idx;
        --fe.cur_ent_rem;
        if (fe.cur_ent_rem == 0U) {
          fe.in_row = false;
          ++fe.cur_row;
          if (fe.cur_row >= fe.num_rows) fe.fetch_done = true;
        }
      }
    }
  }

  bool all_done() const {
    for (unsigned s = 0; s < 2U; ++s) {
      if (!st[s].fetch_done || !st[s].fifo.empty() || !st[s].rob.empty() || !st[s].sbuf.empty())
        return false;
    }
    if (!gather.empty() || !wbb.empty() || dram_win_count() > 0U) return false;
    for (int i = 0; i < 4; ++i) if (mshrs[i].valid) return false;
    return true;
  }

  void flush_dirty_to_mem() {
    // At completion, flush any remaining dirty cache/VB lines to data_mem so host reads see them
    for (auto& cs : cache) {
      for (unsigned w = 0; w < 4U; ++w) {
        if (cs.ways[w].valid && cs.ways[w].dirty) {
          const std::uint32_t set_i = std::uint32_t(&cs - cache.data());
          const std::uint32_t line = (cs.ways[w].tag << 5) | set_i;
          write_mem_line(line, cs.ways[w].words);
          cs.ways[w].dirty = false;
        }
      }
    }
    for (auto& ve : vb) {
      if (ve.dirty) {
        write_mem_line(ve.line, ve.words);
        ve.dirty = false;
      }
    }
  }

  bool run(std::uint32_t max_cycles) {
    // Cycle 1 is first active edge!
    // Wait: let's check startup cycle offset:
    // On 1 row of 128 CONST_MAC val=1:
    //   cycle=1: fetch hdr
    //   cycle=2: fetch ent 0 -> fifo
    //   cycle=3: dispatch ent 0 -> rob (ready_cycle=4)
    //   cycle=4: retire ent 0! -> op 127 (non-final) retires at cycle 131?
    //   Observed for 1row_256_val1: k=0 dt=132! So op 0 retires at cycle 5!
    //   Let's advance cycle=1..max_cycles and check!
    for (cycle = 1U; cycle <= max_cycles; ++cycle) {
      step_dram_completions();
      step_mshr_fills();
      step_dram_scheduler();
      step_gather_grant();
      step_mshr_drain_waiters();
      step_dram_enqueue();
      step_retire();
      step_dispatch();
      step_csr_fetch();
      if (all_done()) {
        flush_dirty_to_mem();
        return true;
      }
    }
    return false;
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

  CoreSim sim(data_, csr0_, csr1_, stream_regs_);
  const bool ok = sim.run(kMaxActiveCycles);
  cycles = ok ? sim.cycle : kMaxActiveCycles;
  last_cycles_ = cycles;
  total_ops_ = sim.total_retired;
  digest_ = sim.digest;
  for (const auto& c : sim.ckpts) {
    pending_checkpoints_.push_back(Checkpoint{c.delta, c.d0, c.d1});
  }
  status_ &= ~1U;
  if (ok) {
    status_ |= 2U;
  } else {
    status_ |= 4U;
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
