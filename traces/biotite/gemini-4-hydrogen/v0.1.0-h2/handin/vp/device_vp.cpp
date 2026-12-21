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

std::uint32_t rotl32(std::uint32_t v, unsigned s) {
  return (v << s) | (v >> (32U - s));
}

unsigned mult_cycles_for(std::uint32_t val) {
  std::int32_t sv = static_cast<std::int32_t>(val);
  std::uint64_t av = sv < 0 ? static_cast<std::uint64_t>(-static_cast<std::int64_t>(sv))
                            : static_cast<std::uint64_t>(sv);
  if (av <= 0xffULL) return 1U;
  if (av <= 0xffffULL) return 2U;
  if (av <= 0xffffffULL) return 3U;
  return 4U;
}

struct OpItem {
  std::uint8_t stream = 0;
  std::uint8_t mode = 0;  // 0=SPMV, 1=UPD, 2=CONST_MAC
  std::uint8_t tag = 0;
  bool is_empty = false;
  bool is_final = false;
  bool needs_gather = false;
  std::uint32_t row_idx = 0;
  std::uint32_t dst_addr = 0;
  std::uint32_t col_or_imm = 0;
  std::uint32_t val = 0;
};

struct RobEntry {
  OpItem op{};
  bool gather_dispatched = false;
  bool gather_done = false;
  bool mult_started = false;
  bool mult_done = false;
  bool row_final_stalled = false;
  unsigned mult_rem = 0;
  std::uint32_t loaded_word = 0;
  std::uint32_t result_word = 0;
  std::uint32_t ready_exec_cycle = 0;
};

struct StoreEntry {
  std::uint32_t addr = 0;
  std::uint32_t val = 0;
  std::uint32_t ready_cycle = 0;
  std::uint8_t stream = 0;
};

struct GatherSlot {
  bool valid = false;
  std::uint8_t stream = 0;
  std::uint8_t mode = 0;  // 0=SPMV, 1=UPD
  std::uint32_t addr = 0;
  std::uint32_t line_addr = 0;
  std::uint32_t val = 0;
  std::uint8_t tag = 0;
  bool waiting_mshr = false;
  std::uint8_t mshr_idx = 0;
  unsigned rbm_rem = 0;
  std::uint32_t arrive_cycle = 0;
  std::uint32_t age = 0;
  struct Waiter {
    std::uint8_t stream = 0;
    RobEntry* rob_ptr = nullptr;
    std::uint8_t mode = 0;
    std::uint32_t addr = 0;
    std::uint32_t val = 0;
  };
  std::vector<Waiter> waiters;
};

struct CacheWay {
  bool valid = false;
  bool dirty = false;
  std::uint8_t owner = 0;
  std::uint32_t tag = 0;
  std::uint32_t line_addr = 0;
  std::array<std::uint32_t, 4> words{};
  std::uint64_t insert_seq = 0;
};

struct VbEntry {
  bool valid = false;
  bool dirty = false;
  std::uint8_t owner = 0;
  std::uint32_t line_addr = 0;
  std::array<std::uint32_t, 4> words{};
  std::uint64_t insert_seq = 0;
};

struct WbbEntry {
  bool valid = false;
  std::uint32_t line_addr = 0;
  std::array<std::uint32_t, 4> words{};
  bool enqueued_dram = false;
};

struct MshrEntry {
  bool valid = false;
  bool is_prefetch = false;
  bool issued_dram = false;
  bool fill_ready = false;
  std::uint32_t fill_ready_cyc = 0;
  std::uint32_t dram_done_cyc = 0;
  std::uint32_t line_addr = 0;
  std::array<std::uint32_t, 4> words{};
  struct Waiter {
    std::uint8_t stream = 0;
    RobEntry* rob_ptr = nullptr;
    std::uint8_t mode = 0;
    std::uint32_t addr = 0;
    std::uint32_t val = 0;
  };
  std::vector<Waiter> waiters;  // up to 4 merged waiters (total 1+4 = 5 ops!)
};

enum class DramClient : std::uint8_t {
  MISS_FILL = 0,
  WRITEBACK = 1,
  STORE_S0 = 2,
  STORE_S1 = 3,
  PREFETCH = 4
};

struct DramReq {
  bool valid = false;
  DramClient client = DramClient::MISS_FILL;
  std::uint32_t addr = 0;       // word addr (for store) or line_addr<<2 (for line)
  std::uint32_t line_addr = 0;  // for fills/WBs
  std::uint32_t store_val = 0;
  std::array<std::uint32_t, 4> wb_words{};
  std::uint8_t bank = 0;
  std::uint8_t row = 0;
  std::uint8_t mshr_idx = 0;
  std::uint8_t wbb_idx = 0;
  std::uint32_t arrive_cycle = 0;
};

struct TrainEntry {
  bool valid = false;
  std::uint8_t key = 0;  // tag + (stream << 5) or tag
  std::uint32_t last_col = 0;
  std::int32_t last_stride = 0;
  bool has_stride = false;
  std::uint64_t lru_seq = 0;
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
  last_cycles_ = 0;

  // Validate config bounds
  bool cfg_ok = true;
  std::array<std::vector<OpItem>, 2> ops;
  for (unsigned s = 0; s < 2U; ++s) {
    const std::uint32_t rbase = stream_regs_[3U * s + 0U];
    const std::uint32_t nrows = stream_regs_[3U * s + 1U];
    const std::uint32_t ebase = stream_regs_[3U * s + 2U];
    const auto& csr = (s == 0U) ? csr0_ : csr1_;
    if (rbase + nrows > 4096U || ebase > 4096U) {
      cfg_ok = false;
      break;
    }
    for (std::uint32_t r = 0; r < nrows; ++r) {
      const std::uint32_t ridx = rbase + r;
      const std::uint32_t lo = load_le32(csr.data() + 8U * ridx);
      const std::uint32_t hi = load_le32(csr.data() + 8U * ridx + 4U);
      const std::uint32_t mode = (lo >> 17U) & 3U;
      const std::uint32_t dst = lo & 0x1ffffU;
      const std::uint32_t nnz = hi & 0xffffU;
      const std::uint32_t eoff = (hi >> 16U) & 0xffffU;
      if (mode > 2U || (mode == 1U && nnz == 0U) ||
          ebase + eoff + nnz > 4096U) {
        cfg_ok = false;
        break;
      }
      if (nnz == 0U) {
        OpItem it;
        it.stream = static_cast<std::uint8_t>(s);
        it.mode = static_cast<std::uint8_t>(mode);
        it.is_empty = true;
        it.is_final = true;
        it.needs_gather = false;
        it.row_idx = r;
        it.dst_addr = dst;
        ops[s].push_back(it);
      } else {
        for (std::uint32_t k = 0; k < nnz; ++k) {
          const std::uint32_t eidx = ebase + eoff + k;
          const std::uint32_t elo = load_le32(csr.data() + 8U * eidx);
          const std::uint32_t ehi = load_le32(csr.data() + 8U * eidx + 4U);
          OpItem it;
          it.stream = static_cast<std::uint8_t>(s);
          it.mode = static_cast<std::uint8_t>(mode);
          it.tag = static_cast<std::uint8_t>((elo >> 17U) & 0x1fU);
          it.is_empty = false;
          it.is_final = (k + 1U == nnz);
          it.col_or_imm = elo & 0x1ffffU;
          it.val = ehi;
          it.needs_gather = (it.val != 0U) && (mode == 0U || mode == 1U);
          it.row_idx = r;
          it.dst_addr = dst;
          ops[s].push_back(it);
        }
      }
    }
    if (!cfg_ok) break;
  }

  if (!cfg_ok) {
    status_ = 4U;
    cycles = 0;
    last_cycles_ = 0;
    return;
  }

  const std::uint32_t expected_total_ops =
      static_cast<std::uint32_t>(ops[0].size() + ops[1].size());

  // Architectural / microarchitectural state
  std::array<std::size_t, 2> fetch_idx{};
  std::array<std::deque<OpItem>, 2> csr_fifo;
  std::array<std::deque<RobEntry>, 2> rob;
  std::array<std::uint32_t, 2> row_acc{};
  std::array<std::deque<StoreEntry>, 2> sb;
  std::array<unsigned, 2> sb_drain_cd{};

  // Shared Gather Service (8 entries)
  std::array<GatherSlot, 8> gather_slots{};
  std::array<unsigned, 2> gather_starve{};
  std::array<std::uint32_t, 2> upd_cd{};
  std::uint8_t gather_rr_pref = 0;

  // Vector Cache (32 sets x 4 ways) & Victim Buffer (4 entries) & WBB (4 entries) & MSHR (4 entries)
  std::array<std::array<CacheWay, 4>, 32> cache{};
  std::array<VbEntry, 4> vb{};
  std::array<WbbEntry, 4> wbb{};
  std::array<MshrEntry, 4> mshrs{};
  std::uint64_t seq_counter = 1ULL;

  // Stride Prefetcher (8 training entries, 32 per-set marks, 4 reservation slots, 0..7 debt)
  std::array<TrainEntry, 8> pref_train{};
  std::uint64_t pref_lru = 1ULL;
  std::array<bool, 32> set_marks{};
  std::array<std::uint32_t, 4> pref_res_slots{};
  std::uint8_t pref_debt = 0;
  std::uint32_t recent_line = 0xffffffffU;
  (void)set_marks;
  (void)pref_res_slots;
  (void)pref_debt;
  (void)recent_line;

  // Memory Scheduler (4-bank open-row, 8-entry window W, refresh)
  std::vector<DramReq> dram_w;
  dram_w.reserve(8);
  std::array<std::int32_t, 4> bank_open_row{-1, -1, -1, -1};
  std::array<std::uint32_t, 4> bank_cmd_until{};
  std::array<std::uint32_t, 4> bank_row_ready{};
  std::array<std::uint32_t, 4> bank_pre_ready{};
  std::uint32_t dram_idle_cycles = 0;
  bool dram_active = false;
  std::uint32_t dram_busy_until = 0;
  DramReq active_dram_req{};
  std::uint32_t refresh_timer = 0;
  std::uint32_t refresh_debt = 0;
  std::uint32_t refresh_busy_until = 0;
  bool refreshing = false;

  auto read_dram_line = [&](std::uint32_t line_addr) -> std::array<std::uint32_t, 4> {
    std::array<std::uint32_t, 4> out{};
    std::uint32_t base = line_addr * 4U;
    for (unsigned w = 0; w < 4U; ++w) {
      out[w] = load_le32(data_.data() + 4U * (base + w));
    }
    return out;
  };

  auto snoop_sb = [&](std::uint8_t req_stream, std::uint32_t addr, bool& hit_own,
                      std::uint32_t& fwd_val, bool& hazard) -> void {
    hit_own = false;
    hazard = false;
    const std::uint32_t line = addr >> 2U;
    // Check own stream SB newest-to-oldest (exact word match forwards)
    for (auto it = sb[req_stream].rbegin(); it != sb[req_stream].rend(); ++it) {
      if (it->addr == addr) {
        hit_own = true;
        fwd_val = it->val;
        return;
      }
    }
    // Check other stream SB or pending DRAM stores (active or dram_w) on same line/addr
    const std::uint8_t other = req_stream ^ 1U;
    for (const auto& se : sb[other]) {
      if ((se.addr >> 2U) == line) {
        hazard = true;
        return;
      }
    }
    if (dram_active &&
        (active_dram_req.client == DramClient::STORE_S0 ||
         active_dram_req.client == DramClient::STORE_S1) &&
        (active_dram_req.addr >> 2U) == line) {
      hazard = true;
      return;
    }
    for (const auto& wr : dram_w) {
      if ((wr.client == DramClient::STORE_S0 || wr.client == DramClient::STORE_S1) &&
          (wr.addr >> 2U) == line) {
        hazard = true;
        return;
      }
    }
  };

  auto lookup_cache_vb = [&](std::uint32_t line_addr, int& out_set, int& out_way,
                             int& out_vb_idx, int& out_wbb_idx) {
    out_set = static_cast<int>(line_addr & 31U);
    out_way = -1;
    out_vb_idx = -1;
    out_wbb_idx = -1;
    const std::uint32_t tag = line_addr >> 5U;
    for (int w = 0; w < 4; ++w) {
      if (cache[out_set][w].valid && cache[out_set][w].tag == tag) {
        out_way = w;
        return;
      }
    }
    for (int v = 0; v < 4; ++v) {
      if (vb[v].valid && vb[v].line_addr == line_addr) {
        out_vb_idx = v;
        return;
      }
    }
    for (int b = 0; b < 4; ++b) {
      if (wbb[b].valid && wbb[b].line_addr == line_addr) {
        out_wbb_idx = b;
        return;
      }
    }
  };

  auto push_to_wbb = [&](std::uint32_t line_addr, const std::array<std::uint32_t, 4>& words) -> bool {
    // Check if WBB has space
    for (int b = 0; b < 4; ++b) {
      if (!wbb[b].valid) {
        wbb[b].valid = true;
        wbb[b].line_addr = line_addr;
        wbb[b].words = words;
        wbb[b].enqueued_dram = false;
        return true;
      }
    }
    return false;
  };

  auto promote_vb_to_cache = [&](int set, int vb_idx) {
    VbEntry tmp = vb[vb_idx];
    // Find victim in cache set (invalid first, else FIFO oldest insert_seq)
    int vic = -1;
    for (int w = 0; w < 4; ++w) {
      if (!cache[set][w].valid) {
        vic = w;
        break;
      }
    }
    if (vic < 0) {
      std::uint64_t best_seq = cache[set][0].insert_seq;
      vic = 0;
      for (int w = 1; w < 4; ++w) {
        if (cache[set][w].insert_seq < best_seq) {
          best_seq = cache[set][w].insert_seq;
          vic = w;
        }
      }
    }
    if (!cache[set][vic].valid) {
      vb[vb_idx].valid = false;
      cache[set][vic].valid = true;
      cache[set][vic].dirty = tmp.dirty;
      cache[set][vic].owner = tmp.owner;
      cache[set][vic].tag = tmp.line_addr >> 5U;
      cache[set][vic].line_addr = tmp.line_addr;
      cache[set][vic].words = tmp.words;
      cache[set][vic].insert_seq = seq_counter++;
    } else {
      CacheWay evicted = cache[set][vic];
      cache[set][vic].valid = true;
      cache[set][vic].dirty = tmp.dirty;
      cache[set][vic].owner = tmp.owner;
      cache[set][vic].tag = tmp.line_addr >> 5U;
      cache[set][vic].line_addr = tmp.line_addr;
      cache[set][vic].words = tmp.words;
      cache[set][vic].insert_seq = seq_counter++;

      vb[vb_idx].valid = true;
      vb[vb_idx].dirty = evicted.dirty;
      vb[vb_idx].owner = evicted.owner;
      vb[vb_idx].line_addr = evicted.line_addr;
      vb[vb_idx].words = evicted.words;
      vb[vb_idx].insert_seq = seq_counter++;
    }
  };

  auto insert_line_into_cache = [&](std::uint32_t line_addr,
                                    const std::array<std::uint32_t, 4>& words,
                                    bool dirty, std::uint8_t owner) -> bool {
    const int set = static_cast<int>(line_addr & 31U);
    int vic = -1;
    for (int w = 0; w < 4; ++w) {
      if (!cache[set][w].valid) {
        vic = w;
        break;
      }
    }
    if (vic >= 0) {
      cache[set][vic].valid = true;
      cache[set][vic].dirty = dirty;
      cache[set][vic].owner = owner;
      cache[set][vic].tag = line_addr >> 5U;
      cache[set][vic].line_addr = line_addr;
      cache[set][vic].words = words;
      cache[set][vic].insert_seq = seq_counter++;
      return true;
    }

    // Need to evict from cache set (FIFO) to VB
    std::uint64_t best_seq = cache[set][0].insert_seq;
    vic = 0;
    for (int w = 1; w < 4; ++w) {
      if (cache[set][w].insert_seq < best_seq) {
        best_seq = cache[set][w].insert_seq;
        vic = w;
      }
    }
    CacheWay evicted = cache[set][vic];

    // Put evicted into VB
    int vb_slot = -1;
    for (int v = 0; v < 4; ++v) {
      if (!vb[v].valid) {
        vb_slot = v;
        break;
      }
    }
    if (vb_slot < 0) {
      // Evict oldest from VB
      std::uint64_t best_vseq = vb[0].insert_seq;
      vb_slot = 0;
      for (int v = 1; v < 4; ++v) {
        if (vb[v].insert_seq < best_vseq) {
          best_vseq = vb[v].insert_seq;
          vb_slot = v;
        }
      }
      if (vb[vb_slot].dirty) {
        if (!push_to_wbb(vb[vb_slot].line_addr, vb[vb_slot].words)) {
          return false;  // Stall fill if WBB full!
        }
      }
    }

    vb[vb_slot].valid = true;
    vb[vb_slot].dirty = evicted.dirty;
    vb[vb_slot].owner = evicted.owner;
    vb[vb_slot].line_addr = evicted.line_addr;
    vb[vb_slot].words = evicted.words;
    vb[vb_slot].insert_seq = seq_counter++;

    cache[set][vic].valid = true;
    cache[set][vic].dirty = dirty;
    cache[set][vic].owner = owner;
    cache[set][vic].tag = line_addr >> 5U;
    cache[set][vic].line_addr = line_addr;
    cache[set][vic].words = words;
    cache[set][vic].insert_seq = seq_counter++;
    return true;
  };

  auto apply_dram_store = [&](std::uint32_t addr, std::uint32_t val) {
    store_le32(data_.data() + 4U * addr, val);
    // Snoop Cache, VB, WBB for coherence
    const std::uint32_t line = addr >> 2U;
    const unsigned off = addr & 3U;
    const int set = static_cast<int>(line & 31U);
    const std::uint32_t tag = line >> 5U;
    for (int w = 0; w < 4; ++w) {
      if (cache[set][w].valid && cache[set][w].tag == tag) {
        cache[set][w].words[off] = val;
      }
    }
    for (int v = 0; v < 4; ++v) {
      if (vb[v].valid && vb[v].line_addr == line) {
        vb[v].words[off] = val;
      }
    }
    for (int b = 0; b < 4; ++b) {
      if (wbb[b].valid && wbb[b].line_addr == line) {
        wbb[b].words[off] = val;
      }
    }
  };

  auto train_prefetch = [&](std::uint8_t stream, std::uint32_t col, std::uint8_t tag) {
    (void)stream;
    const std::uint8_t key = tag;
    int idx = -1;
    for (int i = 0; i < 8; ++i) {
      if (pref_train[i].valid && pref_train[i].key == key) {
        idx = i;
        break;
      }
    }
    if (idx < 0) {
      for (int i = 0; i < 8; ++i) {
        if (!pref_train[i].valid) {
          idx = i;
          break;
        }
      }
      if (idx < 0) {
        idx = 0;
        for (int i = 1; i < 8; ++i) {
          if (pref_train[i].lru_seq < pref_train[idx].lru_seq) idx = i;
        }
      }
      pref_train[idx].valid = true;
      pref_train[idx].key = key;
      pref_train[idx].last_col = col;
      pref_train[idx].last_stride = 0;
      pref_train[idx].has_stride = false;
      pref_train[idx].lru_seq = pref_lru++;
      return;
    }

    const std::int32_t stride =
        static_cast<std::int32_t>(col) - static_cast<std::int32_t>(pref_train[idx].last_col);
    const bool matched = pref_train[idx].has_stride && stride != 0 &&
                         stride == pref_train[idx].last_stride;
    pref_train[idx].last_col = col;
    pref_train[idx].last_stride = stride;
    pref_train[idx].has_stride = (stride != 0);
    pref_train[idx].lru_seq = pref_lru++;

    if (!matched) return;

    const std::int64_t next_col = static_cast<std::int64_t>(col) + stride;
    if (next_col < 0 || next_col >= 0x20000) return;
    const std::uint32_t pline = static_cast<std::uint32_t>(next_col) >> 2U;

    int os = 0, ow = -1, ov = -1, ob = -1;
    lookup_cache_vb(pline, os, ow, ov, ob);
    if (ow >= 0 || ov >= 0 || ob >= 0) return;
    for (const auto& m : mshrs) {
      if (m.valid && m.line_addr == pline) return;
    }
    int free_mshr = -1;
    for (int i = 0; i < 4; ++i) {
      if (!mshrs[i].valid) {
        free_mshr = i;
        break;
      }
    }
    if (free_mshr < 0) return;
    mshrs[free_mshr].valid = true;
    mshrs[free_mshr].is_prefetch = true;
    mshrs[free_mshr].issued_dram = false;
    mshrs[free_mshr].line_addr = pline;
    mshrs[free_mshr].waiters.clear();
  };

  std::uint32_t cyc = 0;
  std::uint32_t last_ckpt_cyc = 0;
  std::uint32_t next_ckpt_ops = 128U;
  static constexpr std::uint32_t kCycleLimit = 2000000U;
  static constexpr std::uint32_t kRefreshPeriod = 1024U;
  static constexpr std::uint32_t kRefreshDuration = 17U;
  static constexpr std::uint32_t kIdleCloseThreshold = 12U;
  static constexpr std::uint32_t kDramStoreAgeLimit = 10U;
  static constexpr std::uint32_t kDramMixedAgeLimit = 36U;

  auto complete_mshr_fill = [&](int idx) {
    auto& m = mshrs[idx];
    if (cyc < m.fill_ready_cyc) return;
    if (m.waiters.empty()) {
      if (insert_line_into_cache(m.line_addr, m.words, false, 0U)) {
        m.valid = false;
        m.fill_ready = false;
      }
      return;
    }
    bool any_upd = false;
    std::uint8_t first_owner = m.waiters[0].stream;
    std::array<std::uint32_t, 4> filled_words = m.words;
    for (const auto& wt : m.waiters) {
      if (wt.mode == 0U) {
        wt.rob_ptr->loaded_word = filled_words[wt.addr & 3U];
      } else {
        std::uint32_t oldv = filled_words[wt.addr & 3U];
        std::uint32_t newv = oldv + wt.val;
        filled_words[wt.addr & 3U] = newv;
        any_upd = true;
        wt.rob_ptr->loaded_word = newv;
      }
    }
    if (insert_line_into_cache(m.line_addr, filled_words, any_upd, first_owner)) {
      for (const auto& wt : m.waiters) {
        wt.rob_ptr->gather_done = true;
        wt.rob_ptr->ready_exec_cycle = cyc + (wt.mode == 0U ? 1U : 2U);
      }
      if (any_upd) {
        upd_cd[first_owner] = 2U;
      }
      m.valid = false;
      m.fill_ready = false;
      m.waiters.clear();
    }
  };

  while (cyc < kCycleLimit) {
    ++cyc;

    // ------------------------------------------------------------------
    // 1. DRAM completion & Bank idle tracking & Refresh
    // ------------------------------------------------------------------
    if (refresh_timer > 0U && (cyc % kRefreshPeriod) == 0U) {
      ++refresh_debt;
    }
    ++refresh_timer;

    if (refreshing && cyc >= refresh_busy_until) {
      refreshing = false;
    }

    if (dram_active && cyc >= dram_busy_until) {
      dram_active = false;
      const auto& req = active_dram_req;
      if (req.client == DramClient::STORE_S0 || req.client == DramClient::STORE_S1) {
        apply_dram_store(req.addr, req.store_val);
      } else if (req.client == DramClient::WRITEBACK) {
        const std::uint32_t base = req.line_addr * 4U;
        const auto& live_words = wbb[req.wbb_idx].words;
        for (unsigned w = 0; w < 4U; ++w) {
          store_le32(data_.data() + 4U * (base + w), live_words[w]);
        }
        wbb[req.wbb_idx].valid = false;
      } else if (req.client == DramClient::MISS_FILL ||
                 req.client == DramClient::PREFETCH) {
        auto& m = mshrs[req.mshr_idx];
        m.words = read_dram_line(m.line_addr);
        for (const auto& wr : dram_w) {
          if ((wr.client == DramClient::STORE_S0 || wr.client == DramClient::STORE_S1) &&
              (wr.addr >> 2U) == m.line_addr) {
            m.words[wr.addr & 3U] = wr.store_val;
          }
        }
        for (int b = 0; b < 4; ++b) {
          if (wbb[b].valid && wbb[b].line_addr == m.line_addr) {
            m.words = wbb[b].words;
          }
        }
        m.fill_ready = true;
        m.fill_ready_cyc = cyc + 7U;
      }
    }

    // Retry pending completed MSHRs
    for (int i = 0; i < 4; ++i) {
      if (mshrs[i].valid && mshrs[i].fill_ready) {
        complete_mshr_fill(i);
      }
    }

    // Global DRAM idle auto-precharge
    bool any_bank_busy = dram_active || refreshing || !dram_w.empty();
    for (unsigned b = 0; b < 4U; ++b) {
      if (cyc < bank_cmd_until[b]) any_bank_busy = true;
    }
    if (!any_bank_busy) {
      ++dram_idle_cycles;
      if (dram_idle_cycles >= kIdleCloseThreshold) {
        bank_open_row = {-1, -1, -1, -1};
      }
    } else {
      dram_idle_cycles = 0U;
    }

    // ------------------------------------------------------------------
    // 2. Retire stage (ROB head -> Accumulate / Digest / SB push)
    // ------------------------------------------------------------------
    for (unsigned s = 0; s < 2U; ++s) {
      if (rob[s].empty()) continue;
      auto& head = rob[s].front();
      if (head.op.is_empty) {
        if (cyc >= head.ready_exec_cycle && sb[s].size() < 4U) {
          sb[s].push_back(StoreEntry{head.op.dst_addr, 0U, cyc, static_cast<std::uint8_t>(s)});
          row_acc[s] = 0U;
          digest_[s] = rotl32(digest_[s], 5U) ^ 0U;
          ++total_ops_;
          rob[s].pop_front();
        }
      } else if (head.op.mode == 1U) {
        // UPD
        if (head.op.val == 0U) {
          if (cyc >= head.ready_exec_cycle) {
            digest_[s] = rotl32(digest_[s], 5U) ^ 0U;
            ++total_ops_;
            rob[s].pop_front();
          }
        } else if (head.gather_done && cyc >= head.ready_exec_cycle) {
          digest_[s] = rotl32(digest_[s], 5U) ^ head.loaded_word;
          ++total_ops_;
          rob[s].pop_front();
        }
      } else {
        // SPMV or CONST_MAC
        if (head.op.val == 0U) {
          if (cyc >= head.ready_exec_cycle) {
            if (head.op.is_final) {
              if (sb[s].size() < 4U) {
                const std::uint32_t res = row_acc[s];
                sb[s].push_back(StoreEntry{head.op.dst_addr, res, cyc, static_cast<std::uint8_t>(s)});
                row_acc[s] = 0U;
                digest_[s] = rotl32(digest_[s], 5U) ^ res;
                ++total_ops_;
                rob[s].pop_front();
              }
            } else {
              digest_[s] = rotl32(digest_[s], 5U) ^ 0U;
              ++total_ops_;
              rob[s].pop_front();
            }
          }
        } else if (head.mult_done) {
          if (head.op.is_final) {
            if (!head.row_final_stalled) {
              // Consume 1 cycle before final store/retire!
              head.row_final_stalled = true;
            } else if (sb[s].size() < 4U) {
              const std::uint32_t res = head.result_word;
              sb[s].push_back(StoreEntry{head.op.dst_addr, res, cyc, static_cast<std::uint8_t>(s)});
              row_acc[s] = 0U;
              digest_[s] = rotl32(digest_[s], 5U) ^ res;
              ++total_ops_;
              rob[s].pop_front();
            }
          } else {
            row_acc[s] = head.result_word;
            digest_[s] = rotl32(digest_[s], 5U) ^ (head.loaded_word * head.op.val);
            ++total_ops_;
            rob[s].pop_front();
          }
        }
      }
    }

    // Checkpoints trigger at end of cycle after both streams may have retired
    while (total_ops_ >= next_ckpt_ops) {
      pending_checkpoints_.push_back(
          Checkpoint{cyc - last_ckpt_cyc, digest_[0], digest_[1]});
      last_ckpt_cyc = cyc;
      next_ckpt_ops += 128U;
    }

    // ------------------------------------------------------------------
    // 3. Execute / Iterative Multiplier per stream
    // ------------------------------------------------------------------
    for (unsigned s = 0; s < 2U; ++s) {
      if (rob[s].empty()) continue;
      auto& head = rob[s].front();
      if (head.op.is_empty || head.op.val == 0U || head.op.mode == 1U) continue;
      if (!head.gather_done || head.mult_done) continue;
      if (!head.mult_started) {
        if (cyc < head.ready_exec_cycle) continue;
        head.mult_started = true;
        head.mult_rem = mult_cycles_for(head.op.val);
      }
      if (head.mult_rem > 0U) {
        --head.mult_rem;
        if (head.mult_rem == 0U) {
          head.mult_done = true;
          std::uint32_t prod = 0;
          if (head.op.mode == 2U) {
            std::int32_t imm = static_cast<std::int32_t>(head.op.col_or_imm << 15U) >> 15;
            prod = static_cast<std::uint32_t>(imm) * head.op.val;
            head.loaded_word = static_cast<std::uint32_t>(imm);
          } else {
            prod = head.loaded_word * head.op.val;
          }
          head.result_word = row_acc[s] + prod;
        }
      }
    }

    // ------------------------------------------------------------------
    // 4. SB Drain -> DRAM Request Window W & WBB -> W & MSHR -> W
    // ------------------------------------------------------------------
    for (unsigned s = 0; s < 2U; ++s) {
      if (sb_drain_cd[s] > 0U) --sb_drain_cd[s];
      if (!sb[s].empty() && sb_drain_cd[s] == 0U && cyc > sb[s].front().ready_cycle &&
          dram_w.size() < 8U) {
        const auto se = sb[s].front();
        sb[s].pop_front();
        sb_drain_cd[s] = 2U;
        DramReq req;
        req.valid = true;
        req.client = (s == 0U) ? DramClient::STORE_S0 : DramClient::STORE_S1;
        req.addr = se.addr;
        req.line_addr = se.addr >> 2U;
        req.store_val = se.val;
        req.bank = static_cast<std::uint8_t>((se.addr >> 15U) & 3U);
        req.row = static_cast<std::uint8_t>((se.addr >> 8U) & 0x7fU);
        req.arrive_cycle = cyc;
        dram_w.push_back(req);
      }
    }

    for (int b = 0; b < 4; ++b) {
      if (wbb[b].valid && !wbb[b].enqueued_dram && dram_w.size() < 8U) {
        wbb[b].enqueued_dram = true;
        DramReq req;
        req.valid = true;
        req.client = DramClient::WRITEBACK;
        req.addr = wbb[b].line_addr * 4U;
        req.line_addr = wbb[b].line_addr;
        req.wb_words = wbb[b].words;
        req.bank = static_cast<std::uint8_t>((req.addr >> 15U) & 3U);
        req.row = static_cast<std::uint8_t>((req.addr >> 8U) & 0x7fU);
        req.wbb_idx = static_cast<std::uint8_t>(b);
        req.arrive_cycle = cyc;
        dram_w.push_back(req);
      }
    }

    for (int i = 0; i < 4; ++i) {
      if (mshrs[i].valid && !mshrs[i].issued_dram && dram_w.size() < 8U) {
        mshrs[i].issued_dram = true;
        DramReq req;
        req.valid = true;
        req.client = mshrs[i].is_prefetch ? DramClient::PREFETCH : DramClient::MISS_FILL;
        req.addr = mshrs[i].line_addr * 4U;
        req.line_addr = mshrs[i].line_addr;
        req.bank = static_cast<std::uint8_t>((req.addr >> 15U) & 3U);
        req.row = static_cast<std::uint8_t>((req.addr >> 8U) & 0x7fU);
        req.mshr_idx = static_cast<std::uint8_t>(i);
        req.arrive_cycle = cyc;
        dram_w.push_back(req);
      }
    }

    // Schedule / precharge-activate per bank, then issue DRAM transfer
    const bool must_refresh = (refresh_debt >= 2U) || (refresh_debt >= 1U && dram_w.empty());
    bool has_read_in_w = false;
    for (const auto& r : dram_w) {
      if (r.client == DramClient::MISS_FILL || r.client == DramClient::PREFETCH) {
        has_read_in_w = true;
        break;
      }
    }
    const std::uint32_t age_lim = has_read_in_w ? kDramMixedAgeLimit : kDramStoreAgeLimit;
    const bool age_expired = !dram_w.empty() && ((cyc - dram_w[0].arrive_cycle) >= age_lim);

    if (!refreshing && !must_refresh && !dram_w.empty()) {
      for (unsigned b = 0; b < 4U; ++b) {
        std::int32_t target_row = -1;
        if (age_expired) {
          if (dram_w[0].bank == b) {
            target_row = dram_w[0].row;
          }
        } else {
          // Keep currently open row if any request for bank b hits it (MISS_FILL/open hit)
          bool has_open_hit = false;
          int first_miss_fill = -1;
          int first_other = -1;
          for (int idx = 0; idx < static_cast<int>(dram_w.size()); ++idx) {
            const auto& r = dram_w[idx];
            if (r.bank != b) continue;
            if (bank_open_row[b] == r.row) has_open_hit = true;
            if (r.client == DramClient::MISS_FILL && first_miss_fill < 0) first_miss_fill = idx;
            if (first_other < 0) first_other = idx;
          }
          if (has_open_hit) {
            target_row = bank_open_row[b];
          } else if (first_miss_fill >= 0) {
            target_row = dram_w[first_miss_fill].row;
          } else if (first_other >= 0) {
            target_row = dram_w[first_other].row;
          }
        }
        if (target_row >= 0 && bank_open_row[b] != target_row) {
          const bool can_pre = (bank_open_row[b] < 0)
                                   ? (cyc >= bank_cmd_until[b])
                                   : (cyc >= bank_cmd_until[b] && cyc >= bank_pre_ready[b]);
          if (can_pre) {
            const unsigned pre = (bank_open_row[b] >= 0) ? 3U : 0U;
            const unsigned act = 3U;
            bank_open_row[b] = target_row;
            bank_row_ready[b] = cyc + pre + act;
            bank_cmd_until[b] = cyc + pre + act;
          }
        }
      }
    }

    // Schedule DRAM if bus free and not refreshing
    if (!refreshing && !dram_active) {
      if (must_refresh) {
        bool all_banks_idle = true;
        for (unsigned b = 0; b < 4U; ++b) {
          if (cyc < bank_cmd_until[b] || cyc < bank_pre_ready[b]) all_banks_idle = false;
        }
        if (all_banks_idle) {
          refreshing = true;
          --refresh_debt;
          refresh_busy_until = cyc + kRefreshDuration;
          bank_open_row = {-1, -1, -1, -1};
          bank_row_ready = {};
        }
      } else if (!dram_w.empty()) {
        int pick = -1;
        if (age_expired) {
          const std::uint8_t b = dram_w[0].bank;
          if (cyc >= bank_cmd_until[b] && cyc >= bank_row_ready[b] &&
              bank_open_row[b] == dram_w[0].row) {
            pick = 0;
          }
        } else {
          // Priority: ready open-row MISS_FILL, then ready open-row PREFETCH/WB/STORE
          for (int idx = 0; idx < static_cast<int>(dram_w.size()); ++idx) {
            const auto& r = dram_w[idx];
            if (cyc < bank_cmd_until[r.bank] || cyc < bank_row_ready[r.bank]) continue;
            if (bank_open_row[r.bank] == r.row) {
              if (pick < 0 ||
                  (r.client == DramClient::MISS_FILL && dram_w[pick].client != DramClient::MISS_FILL)) {
                pick = idx;
              }
            }
          }
        }
        if (pick >= 0) {
          active_dram_req = dram_w[pick];
          dram_w.erase(dram_w.begin() + pick);
          dram_active = true;
          const std::uint8_t b = active_dram_req.bank;
          dram_idle_cycles = 0U;

          if (active_dram_req.client == DramClient::STORE_S0 ||
              active_dram_req.client == DramClient::STORE_S1) {
            dram_busy_until = cyc + 2U;
            bank_row_ready[b] = cyc + 2U;
            bank_cmd_until[b] = cyc + 2U;
            bank_pre_ready[b] = cyc + 5U;  // tWR = 3 after write burst before precharge!
          } else if (active_dram_req.client == DramClient::WRITEBACK) {
            dram_busy_until = cyc + 8U;
            bank_cmd_until[b] = cyc + 8U;
            bank_row_ready[b] = cyc + 8U;
            bank_pre_ready[b] = cyc + 8U;
          } else {
            dram_busy_until = cyc + 8U;
            bank_cmd_until[b] = cyc + 8U;
            bank_row_ready[b] = cyc + 8U;
            bank_pre_ready[b] = cyc + 8U;
          }
        }
      }
    }

    // ------------------------------------------------------------------
    // 5. Gather Service processing (ordered by arrive_cycle, oldest first!)
    // ------------------------------------------------------------------
    for (unsigned s = 0; s < 2U; ++s) {
      if (upd_cd[s] > 0U) --upd_cd[s];
    }
    std::array<int, 8> g_order{0, 1, 2, 3, 4, 5, 6, 7};
    std::sort(g_order.begin(), g_order.end(), [&](int a, int b) {
      if (!gather_slots[a].valid) return false;
      if (!gather_slots[b].valid) return true;
      if (gather_slots[a].arrive_cycle != gather_slots[b].arrive_cycle) {
        return gather_slots[a].arrive_cycle < gather_slots[b].arrive_cycle;
      }
      return gather_slots[a].stream < gather_slots[b].stream;
    });
    for (int g : g_order) {
      if (!gather_slots[g].valid) continue;
      auto& gs = gather_slots[g];
      ++gs.age;
      if (gs.mode == 1U && upd_cd[gs.stream] > 0U) continue;
      // Check SB forwarding / cross-stream & dram_w hazard
      bool hit_own = false, hazard = false;
      std::uint32_t fwd_val = 0;
      snoop_sb(gs.stream, gs.addr, hit_own, fwd_val, hazard);
      if (hit_own) {
        if (gs.mode == 0U) {
          for (auto& wt : gs.waiters) {
            if (wt.mode == 0U && wt.addr == gs.addr) {
              wt.rob_ptr->loaded_word = fwd_val;
              wt.rob_ptr->gather_done = true;
              wt.rob_ptr->ready_exec_cycle = cyc + 1U;
            }
          }
          gs.valid = false;
          gs.waiters.clear();
        }
        continue;
      }
      if (hazard) continue;

      // Check cache / VB / WBB / MSHR
      int set = 0, way = -1, vb_idx = -1, wbb_idx = -1;
      lookup_cache_vb(gs.line_addr, set, way, vb_idx, wbb_idx);
      if (vb_idx >= 0) {
        promote_vb_to_cache(set, vb_idx);
        lookup_cache_vb(gs.line_addr, set, way, vb_idx, wbb_idx);
      }

      if (way >= 0) {
        if (gs.mode == 1U) upd_cd[gs.stream] = 2U;
        for (auto& wt : gs.waiters) {
          if (wt.mode == 0U) {
            wt.rob_ptr->loaded_word = cache[set][way].words[wt.addr & 3U];
            wt.rob_ptr->gather_done = true;
            wt.rob_ptr->ready_exec_cycle = cyc + 1U;
          } else {
            std::uint32_t nv = cache[set][way].words[wt.addr & 3U] + wt.val;
            cache[set][way].words[wt.addr & 3U] = nv;
            cache[set][way].dirty = true;
            wt.rob_ptr->loaded_word = nv;
            wt.rob_ptr->gather_done = true;
            wt.rob_ptr->ready_exec_cycle = cyc + 2U;
          }
        }
        gs.valid = false;
        gs.waiters.clear();
        continue;
      }

      if (wbb_idx >= 0) {
        if (gs.mode == 1U) upd_cd[gs.stream] = 2U;
        auto words = wbb[wbb_idx].words;
        for (auto& wt : gs.waiters) {
          if (wt.mode == 0U) {
            wt.rob_ptr->loaded_word = words[wt.addr & 3U];
            wt.rob_ptr->gather_done = true;
            wt.rob_ptr->ready_exec_cycle = cyc + 1U;
          } else {
            words[wt.addr & 3U] += wt.val;
            wbb[wbb_idx].words[wt.addr & 3U] = words[wt.addr & 3U];
            wt.rob_ptr->loaded_word = words[wt.addr & 3U];
            wt.rob_ptr->gather_done = true;
            wt.rob_ptr->ready_exec_cycle = cyc + 2U;
          }
        }
        gs.valid = false;
        gs.waiters.clear();
        continue;
      }

      // Cache/VB/WBB miss: attach to existing non-completed MSHR or allocate new MSHR
      int m_idx = -1;
      for (int i = 0; i < 4; ++i) {
        if (mshrs[i].valid && mshrs[i].line_addr == gs.line_addr) {
          m_idx = i;
          break;
        }
      }
      if (m_idx >= 0) {
        if (!mshrs[m_idx].fill_ready &&
            mshrs[m_idx].waiters.size() + gs.waiters.size() <= 5U) {
          for (const auto& wt : gs.waiters) {
            mshrs[m_idx].waiters.push_back(
                MshrEntry::Waiter{wt.stream, wt.rob_ptr, wt.mode, wt.addr, wt.val});
          }
          mshrs[m_idx].is_prefetch = false;
          gs.valid = false;
          gs.waiters.clear();
        }
      } else {
        for (int i = 0; i < 4; ++i) {
          if (!mshrs[i].valid) {
            m_idx = i;
            break;
          }
        }
        if (m_idx >= 0 && gs.waiters.size() <= 5U) {
          mshrs[m_idx].valid = true;
          mshrs[m_idx].is_prefetch = false;
          mshrs[m_idx].issued_dram = false;
          mshrs[m_idx].fill_ready = false;
          mshrs[m_idx].line_addr = gs.line_addr;
          mshrs[m_idx].waiters.clear();
          for (const auto& wt : gs.waiters) {
            mshrs[m_idx].waiters.push_back(
                MshrEntry::Waiter{wt.stream, wt.rob_ptr, wt.mode, wt.addr, wt.val});
          }
          train_prefetch(gs.stream, gs.addr, gs.tag);
          gs.valid = false;
          gs.waiters.clear();
        }
      }
    }

    // ------------------------------------------------------------------
    // 6. Dispatch (CSR FIFO -> Gather ROB + Gather Service)
    // ------------------------------------------------------------------
    std::array<bool, 2> wants_gather{};
    for (unsigned s = 0; s < 2U; ++s) {
      if (!csr_fifo[s].empty() && rob[s].size() < 8U) {
        if (!csr_fifo[s].front().needs_gather) {
          RobEntry re;
          re.op = csr_fifo[s].front();
          re.gather_dispatched = true;
          re.gather_done = true;
          const bool bypass_exec = (re.op.is_empty || re.op.val == 0U);
          re.ready_exec_cycle = cyc + (bypass_exec ? 3U : 2U);
          rob[s].push_back(re);
          csr_fifo[s].pop_front();
        } else {
          // Check unretired store RAW hazard in same stream ROB
          bool raw_rob_hazard = false;
          const std::uint32_t col = csr_fifo[s].front().col_or_imm;
          for (const auto& re : rob[s]) {
            if (re.op.is_final && re.op.mode != 1U && re.op.dst_addr == col) {
              raw_rob_hazard = true;
              break;
            }
          }
          if (!raw_rob_hazard) wants_gather[s] = true;
        }
      }
    }

    int free_gslots = 0;
    for (int g = 0; g < 8; ++g) {
      if (!gather_slots[g].valid) ++free_gslots;
    }

    auto try_admit_gather = [&](unsigned s) -> bool {
      if (!wants_gather[s]) return false;
      const auto& op = csr_fifo[s].front();
      const std::uint32_t line = op.col_or_imm >> 2U;
      // Check cross-stream / gather-slot coalescing (only SPMV+SPMV, or check mode?)
      if (op.mode == 0U) {
        for (int g = 0; g < 8; ++g) {
          if (gather_slots[g].valid && gather_slots[g].line_addr == line &&
              gather_slots[g].mode == 0U) {
            RobEntry re;
            re.op = op;
            re.gather_dispatched = true;
            rob[s].push_back(re);
            gather_slots[g].waiters.push_back(GatherSlot::Waiter{
                static_cast<std::uint8_t>(s), &rob[s].back(), op.mode, op.col_or_imm, op.val});
            csr_fifo[s].pop_front();
            return true;
          }
        }
      }
      int empty_g = -1;
      for (int g = 0; g < 8; ++g) {
        if (!gather_slots[g].valid) {
          empty_g = g;
          break;
        }
      }
      if (empty_g < 0) return false;
      RobEntry re;
      re.op = op;
      re.gather_dispatched = true;
      rob[s].push_back(re);
      auto& gs = gather_slots[empty_g];
      gs.valid = true;
      gs.stream = static_cast<std::uint8_t>(s);
      gs.mode = op.mode;
      gs.addr = op.col_or_imm;
      gs.line_addr = line;
      gs.val = op.val;
      gs.tag = op.tag;
      gs.arrive_cycle = cyc;
      gs.age = 0U;
      gs.waiters.clear();
      gs.waiters.push_back(GatherSlot::Waiter{
          static_cast<std::uint8_t>(s), &rob[s].back(), op.mode, op.col_or_imm, op.val});
      csr_fifo[s].pop_front();
      return true;
    };

    if (wants_gather[0] && wants_gather[1] && free_gslots == 1) {
      std::uint8_t first = gather_rr_pref;
      if (gather_starve[0] >= 4U) first = 0U;
      else if (gather_starve[1] >= 4U) first = 1U;
      if (try_admit_gather(first)) {
        gather_starve[first] = 0U;
        ++gather_starve[first ^ 1U];
        gather_rr_pref = first ^ 1U;
      }
    } else {
      for (unsigned i = 0; i < 2U; ++i) {
        unsigned s = (gather_rr_pref + i) & 1U;
        if (wants_gather[s] && try_admit_gather(s)) {
          gather_starve[s] = 0U;
        }
      }
    }

    // ------------------------------------------------------------------
    // 7. Requester Fetch (0/1 -> CSR FIFO, 8 entries per stream)
    // ------------------------------------------------------------------
    for (unsigned s = 0; s < 2U; ++s) {
      if (fetch_idx[s] < ops[s].size() && csr_fifo[s].size() < 8U) {
        csr_fifo[s].push_back(ops[s][fetch_idx[s]]);
        ++fetch_idx[s];
      }
    }

    // ------------------------------------------------------------------
    // 8. Check termination (both streams done, pending stores & WBs done)
    // ------------------------------------------------------------------
    const bool streams_done = (total_ops_ == expected_total_ops) &&
                              csr_fifo[0].empty() && csr_fifo[1].empty() &&
                              rob[0].empty() && rob[1].empty();
    bool wbb_empty = true;
    for (int b = 0; b < 4; ++b) {
      if (wbb[b].valid) wbb_empty = false;
    }
    bool mshr_active = false;
    for (int i = 0; i < 4; ++i) {
      if (mshrs[i].valid) mshr_active = true;
    }
    if (streams_done && sb[0].empty() && sb[1].empty() && wbb_empty &&
        !mshr_active && dram_w.empty() && !dram_active) {
      break;
    }
  }

  // Note: ROB uses pointers (&rob[s].back()), std::deque invalidates refs on pop_front?
  // Wait: std::deque NEVER invalidates pointers/references to existing elements on push_back or pop_front!

  cycles = cyc;
  last_cycles_ = cyc;
  if (cyc >= kCycleLimit) {
    status_ = 4U;
  } else {
    status_ = 2U;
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
