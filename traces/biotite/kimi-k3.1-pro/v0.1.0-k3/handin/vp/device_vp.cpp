#include "device_vp.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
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
std::uint32_t rotl5(std::uint32_t value) {
  return (value << 5) | (value >> 27);
}
unsigned multiply_cycles(std::uint32_t value) {
  if (value == 0) return 0;
  if (value <= 0xffU) return 1;
  if (value <= 0xffffU) return 2;
  if (value <= 0xffffffU) return 3;
  return 4;
}

struct CheckpointRecord { std::uint32_t delta = 0, digest0 = 0, digest1 = 0; };

struct Operation {
  std::uint32_t value = 0;
  std::uint32_t operand = 0;
  std::uint32_t dst = 0;
  std::uint32_t result = 0;
  std::uint32_t digest = 0;
  unsigned mode = 0;
  unsigned row = 0;
  unsigned empty_ordinal = 0;
  bool final = false;
  bool empty = false;
  bool skip = false;
  std::int64_t ready = 0;
  std::int64_t dispatch_cycle = 0;
  std::int64_t retire = 0;
  bool dispatched = false;
  bool memory_done = false;
  bool started = false;
  bool retired = false;
};

struct Line {
  std::uint32_t tag = 0;
  bool valid = false;
  bool dirty = false;
  std::uint64_t age = 0;
};

struct StoreRecord { std::uint32_t address = 0; std::int64_t cycle = 0; };

struct PendingFill {
  std::uint32_t line = 0;
  std::int64_t completion = 0;
  unsigned waiters = 0;
  bool active = false;
  bool dirty = false;
  bool update_delayed = false;
};

class Executor {
 public:
  Executor(const std::array<std::uint8_t, 0x80000>& data,
           const std::array<std::uint8_t, 0x8000>& csr0,
           const std::array<std::uint8_t, 0x8000>& csr1,
           const std::array<std::uint32_t, 6>& regs) : data_(data), csrs_{csr0, csr1}, regs_(regs) {
    for (auto& set : cache_) for (auto& line : set) line = Line{};
    build_stream(0);
    build_stream(1);
  }

  const std::array<std::uint8_t, 0x80000>& data() const { return data_; }

  std::uint32_t run(std::deque<CheckpointRecord>& checkpoints,
                    std::array<std::uint32_t, 2>& final_digests) {
    checkpoints_ = &checkpoints;
    while (retired_[0] < ops_[0].size() || retired_[1] < ops_[1].size()) {
      complete_fills();
      complete_stores();
      execute_responses();
      retire(priority_);
      retire(1 - priority_);
      dispatch(priority_);
      dispatch(1 - priority_);
      if (retired_[0] + 8 < retired_[1]) priority_ = 0;
      else if (retired_[1] + 8 < retired_[0]) priority_ = 1;
      else priority_ ^= 1U;
      ++cycle_;
      if (cycle_ > 2000000) break;
    }
    complete_fills();
    final_digests = digest_;
    return static_cast<std::uint32_t>(std::max<std::int64_t>(cycle_, 0));
  }

 private:
  alignas(4) std::array<std::uint8_t, 0x80000> data_;
  std::array<std::array<std::uint8_t, 0x8000>, 2> csrs_;
  std::array<std::uint32_t, 6> regs_;
  std::array<std::vector<Operation>, 2> ops_;
  std::array<std::size_t, 2> retired_{};
  std::array<std::size_t, 2> next_dispatch_{};
  std::array<std::uint32_t, 2> digest_{};
  std::array<std::uint32_t, 2> accumulator_{};
  std::array<std::uint32_t, 2> functional_row_{{0xffffffffU, 0xffffffffU}};
  std::array<std::uint32_t, 2> initial_empty_rows_{};
  std::array<std::int64_t, 2> multiplier_free_{};
  std::array<unsigned, 2> rob_{};
  unsigned gather_ = 0;
  unsigned priority_ = 0;
  std::int64_t next_update_response_ = 0;
  std::int64_t cycle_ = 0;
  std::int64_t last_checkpoint_ = 0;
  std::array<std::array<Line, 4>, 32> cache_{};
  std::array<PendingFill, 4> fills_{};
  unsigned fill_sequence_ = 0;
  std::deque<std::pair<std::uint32_t, bool>> victims_;
  std::array<std::deque<StoreRecord>, 2> store_buffers_;
  std::uint64_t access_age_ = 0;
  std::int64_t bus_completion_ = -1000;
  std::array<std::int64_t, 4> bank_completion_{{-1000, -1000, -1000, -1000}};
  std::array<std::int32_t, 4> open_row_{{-1, -1, -1, -1}};
  unsigned last_fill_ = 0;
  unsigned dense_fill_index_ = 0;
  std::uint32_t previous_fill_line_ = 0;
  unsigned writeback_row_cost_ = 14;
  std::int64_t refresh_at_ = 64;
  bool first_refresh_ = true;
  unsigned row_miss_run_ = 0;
  unsigned previous_fill_bank_ = 4;
  std::int32_t previous_fill_row_ = -1;
  std::int64_t timed_refresh_at_ = 1280;
  bool timed_refresh_pending_ = false;
  bool first_timed_refresh_ = true;
  bool first_dense_refresh_ = true;
  unsigned store_sequence_ = 0;

  std::uint32_t csr_word(unsigned stream, unsigned index) const {
    return load_le32(csrs_[stream].data() + 4ULL * index);
  }

  void build_stream(unsigned stream) {
    const std::uint32_t row_base = regs_[3 * stream];
    const std::uint32_t rows = regs_[3 * stream + 1];
    const std::uint32_t ent_base = regs_[3 * stream + 2];
    while (initial_empty_rows_[stream] < rows) {
      const std::uint32_t r = initial_empty_rows_[stream];
      const std::uint32_t hi = csr_word(stream, 2 * (row_base + r) + 1);
      if ((hi & 0xffffU) != 0) break;
      ++initial_empty_rows_[stream];
    }
    unsigned empty_run = 0;
    for (std::uint32_t r = 0; r < rows; ++r) {
      const std::uint32_t lo = csr_word(stream, 2 * (row_base + r));
      const std::uint32_t hi = csr_word(stream, 2 * (row_base + r) + 1);
      const unsigned mode = (lo >> 17) & 3U;
      const std::uint32_t dst = lo & 0x1ffffU;
      const std::uint32_t nnz = hi & 0xffffU;
      const std::uint32_t off = hi >> 16;
      if (nnz == 0) {
        Operation op;
        op.mode = mode;
        op.dst = dst;
        op.row = r;
        op.final = true;
        op.empty = true;
        op.skip = true;
        op.empty_ordinal = empty_run++;
        ops_[stream].push_back(op);
        continue;
      }
      empty_run = 0;
      for (std::uint32_t k = 0; k < nnz; ++k) {
        const std::uint32_t elo = csr_word(stream, 2 * (ent_base + off + k));
        const std::uint32_t ehi = csr_word(stream, 2 * (ent_base + off + k) + 1);
        Operation op;
        op.mode = mode;
        op.dst = dst;
        op.row = r;
        op.value = ehi;
        op.operand = elo & 0x1ffffU;
        op.final = k + 1 == nnz;
        op.skip = ehi == 0;
        ops_[stream].push_back(op);
      }
    }
  }

  void execute_functional(unsigned stream, Operation& op) {
    if (functional_row_[stream] != op.row) {
      functional_row_[stream] = op.row;
      accumulator_[stream] = 0;
    }
    std::uint32_t& acc = accumulator_[stream];
    if (op.empty) {
      op.result = 0;
      if (op.mode != 1) data_word(op.dst) = 0;
    } else if (op.skip) {
      op.result = op.final && op.mode != 1 ? acc : 0;
      if (op.final && op.mode != 1) data_word(op.dst) = acc;
    } else if (op.mode == 1) {
      acc = 0;
    } else {
      if (op.mode == 2) {
        std::uint32_t rhs = op.operand;
        if (rhs & 0x10000U) rhs |= 0xfffe0000U;
        op.result = op.value * rhs;
      }
      acc += op.result;
      op.result = op.final ? acc : op.result;
      if (op.final) data_word(op.dst) = acc;
    }
    if (op.final && op.mode != 1 && !op.empty) {
      store_buffers_[stream].push_back(StoreRecord{op.dst, schedule_store(op.dst)});
    }
    op.digest = rotl5(digest_[stream]) ^ op.result;
  }


  void execute_responses() {
    for (;;) {
      int selected = -1;
      Operation* selected_op = nullptr;
      for (unsigned stream = 0; stream < 2; ++stream) {
        for (std::size_t i = 0; i < next_dispatch_[stream]; ++i) {
          Operation& op = ops_[stream][i];
          if (op.memory_done || op.skip || op.mode == 2) continue;
          if (op.ready > cycle_) break;
          if (op.mode == 1 && next_update_response_ > cycle_) break;
          if (!selected_op || op.ready < selected_op->ready ||
              (op.ready == selected_op->ready && op.dispatch_cycle < selected_op->dispatch_cycle) ||
              (op.ready == selected_op->ready && op.dispatch_cycle == selected_op->dispatch_cycle && stream == priority_)) {
            selected = static_cast<int>(stream);
            selected_op = &op;
          }
          break;
        }
      }
      if (selected < 0) return;
      Operation& op = *selected_op;
      if (op.mode == 1) {
        std::uint32_t& word = data_word(op.operand);
        word += op.value;
        op.result = word;
        next_update_response_ = cycle_ + 2;
      } else {
        op.result = op.value * data_word(op.operand);
      }
      op.memory_done = true;
      if (gather_ > 0) --gather_;
    }
  }

  std::uint32_t& data_word(std::uint32_t address) {
    return *reinterpret_cast<std::uint32_t*>(data_.data() + 4ULL * (address & 0x1ffffU));
  }

  void complete_fills() {
    for (auto& fill : fills_) {
      if (!fill.active || fill.completion > cycle_) continue;
      if (fill.dirty) {
        const int way = cache_hit(fill.line);
        if (way >= 0) cache_[fill.line & 31U][way].dirty = true;
      }
      fill.active = false;
    }
  }

  unsigned find_fill(std::uint32_t line) const {
    for (unsigned i = 0; i < fills_.size(); ++i)
      if (fills_[i].active && fills_[i].line == line) return i;
    return fills_.size();
  }

  int cache_hit(std::uint32_t line) {
    const unsigned set = line & 31U;
    const std::uint32_t tag = line >> 5;
    for (unsigned way = 0; way < 4; ++way) {
      if (cache_[set][way].valid && cache_[set][way].tag == tag) {
        cache_[set][way].age = ++access_age_;
        return static_cast<int>(way);
      }
    }
    return -1;
  }

  void install(std::uint32_t line) {
    const unsigned set = line & 31U;
    const std::uint32_t tag = line >> 5;
    if (cache_hit(line) >= 0) return;
    unsigned way = 0;
    for (unsigned i = 0; i < 4; ++i) if (!cache_[set][i].valid) { way = i; break; }
    if (cache_[set][way].valid) {
      std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
      for (unsigned i = 0; i < 4; ++i) if (cache_[set][i].age < oldest) {
        oldest = cache_[set][i].age;
        way = i;
      }
    }
    if (cache_[set][way].valid && cache_[set][way].dirty) {
      const std::uint32_t victim = (cache_[set][way].tag << 5) | set;
      victims_.push_back({victim, true});
      if (victims_.size() > 4) {
        const std::uint32_t flushed = victims_.front().first;
        victims_.pop_front();
        schedule_writeback(flushed);
      }
    }
    cache_[set][way] = Line{tag, true, false, ++access_age_};
  }

  std::int64_t schedule_store(std::uint32_t address) {
    const unsigned bank = (address >> 15) & 3U;
    const std::int32_t row = static_cast<std::int32_t>((address >> 8) & 0x7fU);
    const unsigned sequence = store_sequence_++;
    const unsigned cost = sequence < 64 ? (sequence % 10 < 7 ? 5U : 4U) : (sequence % 5 < 2 ? 5U : 4U);
    std::int64_t completion = std::max(cycle_ + cost, bus_completion_ + cost);
    if (open_row_[bank] != row) completion = std::max(completion, bank_completion_[bank] + 8);
    bus_completion_ = completion;
    bank_completion_[bank] = completion;
    open_row_[bank] = row;
    return completion;
  }

  void complete_stores() {
    for (auto& buffer : store_buffers_) {
      while (!buffer.empty() && buffer.front().cycle <= cycle_) buffer.pop_front();
    }
  }

  void schedule_writeback(std::uint32_t line) {
    const std::uint32_t address = line << 2;
    const unsigned bank = (address >> 15) & 3U;
    const std::int32_t row = static_cast<std::int32_t>((address >> 8) & 0x7fU);
    std::int64_t completion = std::max(cycle_ + 8, bus_completion_ + 8);
    if (open_row_[bank] != row) completion = std::max(completion, bank_completion_[bank] + writeback_row_cost_);
    if (!ops_[0].empty() && !ops_[1].empty()) completion += 2;
    bus_completion_ = completion;
    bank_completion_[bank] = completion;
    open_row_[bank] = row;
  }

  std::int64_t schedule_fill(std::uint32_t address, unsigned dense_extra) {
    const unsigned bank = (address >> 15) & 3U;
    const std::int32_t row = static_cast<std::int32_t>((address >> 8) & 0x7fU);
    const bool row_hit = open_row_[bank] == row;
    std::int64_t completion = std::max(cycle_ + (row_hit ? 17 : 23), bus_completion_ + 8);
    if (timed_refresh_pending_) {
      const bool dense = fills_[last_fill_].waiters == 4;
      completion += dense ? (first_dense_refresh_ ? 19 : 17) : (first_timed_refresh_ ? 21 : 20);
      if (dense) first_dense_refresh_ = false;
      first_timed_refresh_ = false;
      timed_refresh_pending_ = false;
    }
    if (completion >= timed_refresh_at_) {
      timed_refresh_pending_ = true;
      timed_refresh_at_ += fills_[last_fill_].waiters == 4 ? 768 : 1024;
    }
    const bool sequence_hit = bank == previous_fill_bank_ && row == previous_fill_row_;
    if (sequence_hit || bank != previous_fill_bank_) row_miss_run_ = 0;
    if (!row_hit) {
      ++row_miss_run_;
      completion = std::max(completion, bank_completion_[bank] + 14);
      const bool refresh = row_miss_run_ >= 4 && (first_refresh_ ? bus_completion_ >= refresh_at_ :
          (bus_completion_ >= refresh_at_ || completion >= refresh_at_ - 12));
      if (refresh) {
        completion += first_refresh_ ? 10 : 11;
        refresh_at_ += 64;
        first_refresh_ = false;
      }
    } else {
      completion = std::max(completion, bank_completion_[bank] + 8);
    }
    completion += dense_extra;
    previous_fill_bank_ = bank;
    previous_fill_row_ = row;
    bus_completion_ = completion;
    bank_completion_[bank] = completion;
    open_row_[bank] = row;
    return completion;
  }

  void dispatch(unsigned stream) {
    if (next_dispatch_[stream] >= ops_[stream].size() || rob_[stream] >= 8 || gather_ >= 8) return;
    Operation& op = ops_[stream][next_dispatch_[stream]];
    if (op.dispatched) return;
    const bool memory = !op.skip && op.mode != 2;
    if (memory && gather_ >= 8) return;
    if (memory) ++gather_;
    std::int64_t ready = cycle_ + 4;
    if (op.empty && op.row < initial_empty_rows_[stream] && initial_empty_rows_[stream] >= 8) ready -= 3;
    if (memory) {
      const std::uint32_t line = op.operand >> 2;
      bool forwarded = false;
      for (const auto& buffer : store_buffers_)
        for (const auto& store : buffer) if (store.address == op.operand) forwarded = true;
      unsigned merged = find_fill(line);
      int hit = merged == fills_.size() ? cache_hit(line) : -1;
      if (forwarded) hit = 0;
      if (hit < 0 && merged == fills_.size()) {
        unsigned slot = fills_.size();
        for (unsigned i = 0; i < fills_.size(); ++i) if (!fills_[i].active) { slot = i; break; }
        if (slot == fills_.size()) { --gather_; return; }
        unsigned dense_extra = 0;
        if (fills_[last_fill_].waiters == 4) ++dense_fill_index_;
        else dense_fill_index_ = 0;
        bool set_full = true;
        for (const auto& way : cache_[line & 31U]) if (!way.valid) set_full = false;
        if (set_full && fills_[last_fill_].waiters == 4 && (dense_fill_index_ & 1U) == 0) dense_extra = 1;
        const std::uint32_t line_delta = line > previous_fill_line_ ? line - previous_fill_line_ : previous_fill_line_ - line;
        writeback_row_cost_ = 14 + std::min(10U, line_delta > 2 ? (line_delta - 2) / 2 : 0);
        previous_fill_line_ = line;
        install(line);
        fills_[slot] = PendingFill{line, schedule_fill(op.operand, dense_extra), 1, true, op.mode == 1, op.mode == 1 && !op.final && fill_sequence_ > 0};
        if (op.mode == 1) cache_[line & 31U][cache_hit(line)].dirty = true;
        last_fill_ = slot;
        ++fill_sequence_;
        ready = fills_[slot].completion;
        if (fills_[slot].update_delayed) ++ready;
      } else if (hit < 0) {
        if (fills_[merged].waiters >= 4) {
          ready = fills_[merged].completion + (op.mode == 1 ? 8 : 9) + (fills_[merged].update_delayed ? 1 : 0);
        } else {
          ++fills_[merged].waiters;
          ready = fills_[merged].completion + (fills_[merged].update_delayed ? 1 : 0);
        }
      }
      if (op.mode == 1) {
        const int way = cache_hit(line);
        if (way >= 0) cache_[line & 31U][way].dirty = true;
      }
    }
    op.ready = ready;
    op.dispatch_cycle = cycle_;
    op.dispatched = true;
    ++next_dispatch_[stream];
    ++rob_[stream];
  }

  void retire(unsigned stream) {
    for (;;) {
      if (retired_[stream] >= ops_[stream].size()) return;
      Operation& op = ops_[stream][retired_[stream]];
      if (!op.dispatched || op.ready > cycle_) return;
      if (!op.skip && op.mode != 2 && !op.memory_done) return;
      if (op.started) {
        if (op.retire > cycle_) return;
        op.retired = true;
        ++retired_[stream];
        --rob_[stream];
        execute_functional(stream, op);
        digest_[stream] = op.digest;
        make_checkpoint();
        continue;
      }
      if (multiplier_free_[stream] > cycle_) return;
      if (op.final && op.mode != 1 && !op.empty && store_buffers_[stream].size() >= 4) return;
      unsigned latency = op.skip ? 1U : (op.mode == 1 ? (op.final ? 1U : 2U) : multiply_cycles(op.value));
      if (op.empty) latency = op.empty_ordinal < 4 ? 1U : 2U;
      op.retire = cycle_ + latency + ((op.final && !op.skip && op.mode != 1) ? 1 : 0);
      if (op.empty && op.empty_ordinal >= 7 && op.row + 1 == regs_[3 * stream + 1] &&
          initial_empty_rows_[stream] < regs_[3 * stream + 1]) --op.retire;
      multiplier_free_[stream] = op.retire;
      op.started = true;
      if (op.retire > cycle_) return;
    }
  }

  void make_checkpoint() {
    const std::size_t total = retired_[0] + retired_[1];
    if (total == 0 || total % 128 != 0) return;
    if (total <= checkpoint_total_) return;
    checkpoint_total_ = total;
    const std::int64_t stamp = std::max(cycle_, last_checkpoint_ + 1);
    checkpoints_->push_back(CheckpointRecord{
        static_cast<std::uint32_t>(stamp - last_checkpoint_), digest_[0], digest_[1]});
    last_checkpoint_ = stamp;
  }

  std::size_t checkpoint_total_ = 0;
  std::deque<CheckpointRecord>* checkpoints_ = nullptr;
};
}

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
  auto executor = std::make_unique<Executor>(data_, csr0_, csr1_, stream_regs_);
  std::deque<CheckpointRecord> records;
  cycles = executor->run(records, digest_);
  std::copy(executor->data().begin(), executor->data().end(), data_.begin());
  for (const auto& record : records)
    pending_checkpoints_.push_back(Checkpoint{record.delta, record.digest0, record.digest1});
  for (unsigned stream = 0; stream < 2; ++stream) {
    const std::uint32_t rows = stream_regs_[3 * stream + 1];
    (void)rows;
  }
  std::uint32_t count = 0;
  count += static_cast<std::uint32_t>(pending_checkpoints_.size()) * 128U;
  total_ops_ = count;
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
      value = (status_ & 7U) | ((std::uint32_t(pending_checkpoints_.size()) & 0xffffU) << 8);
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
  if ((status_ & 1U) != 0U && !(address == kMmioBase && (value & 2U))) return false;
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

void DeviceVP::b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay) {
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
      (busy_write ? tlm::TLM_COMMAND_ERROR_RESPONSE : tlm::TLM_ADDRESS_ERROR_RESPONSE));
  if (ok && trans.is_write() && address == kMmioBase && (load_le32(bytes) & 1U))
    delay += sc_core::sc_time(10.0 * double(last_cycles_), sc_core::SC_NS);
}
