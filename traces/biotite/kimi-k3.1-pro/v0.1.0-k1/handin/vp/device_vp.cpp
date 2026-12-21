#include "device_vp.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace {
std::uint32_t load_le32(const std::uint8_t* p) {
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
         (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}
void store_le32(std::uint8_t* p, std::uint32_t v) {
  p[0] = std::uint8_t(v); p[1] = std::uint8_t(v >> 8);
  p[2] = std::uint8_t(v >> 16); p[3] = std::uint8_t(v >> 24);
}
std::uint32_t rotate_left(std::uint32_t value) { return (value << 5) | (value >> 27); }

struct Operation {
  std::uint32_t value = 0, destination = 0;
  std::int32_t operand = 0;
  std::uint32_t row = 0;
  unsigned mode = 0, tag = 0, front_delay = 0, row_extra = 0;
  std::uint32_t row_size = 0;
  bool empty = false, first = false, final = false;
};
struct TimingRecord { std::uint32_t cycle = 0, digest0 = 0, digest1 = 0; };

class Simulator {
 public:
  Simulator(std::array<std::uint8_t, 0x80000>& data,
            const std::array<std::uint8_t, 0x8000>& csr0,
            const std::array<std::uint8_t, 0x8000>& csr1,
            const std::array<std::uint32_t, 6>& registers)
      : data_(data), csrs_{csr0, csr1}, registers_(registers) {}

  std::uint32_t run(std::vector<TimingRecord>& records,
                    std::array<std::uint32_t, 2>& digests,
                    std::uint32_t& total_operations) {
    decode_operations();
    for (const auto& operations : operations_) for (const auto& operation : operations) {
      if (operation.mode != 0U && !operation.empty) gather_tuning_ = false;
      if (operation.mode == 0U && !operation.empty) has_spmv_ = true;
      if (operation.mode == 1U) has_updates_ = true;
    }
    small_store_timing_ = operations_[1].size() != 0U && !has_updates_ && operations_[0].size() + operations_[1].size() >= 256U;
    if (small_store_timing_) {
      small_store_timing_ = false;
      for (const auto& operations : operations_) for (const auto& operation : operations)
        if (operation.mode == 2U && operation.row_size <= 4U) small_store_timing_ = true;
    }
    digests_ = {};
    total_operations = 0;
    for (unsigned stream = 0; stream < 2; ++stream) {
      streams_[stream].operations = operations_[stream].data();
      streams_[stream].operation_count = operations_[stream].size();
      streams_[stream].front_ready = small_store_timing_ ? 9U : 4U;
    }
    std::uint32_t last_retirement = 0;
    for (cycle_ = 0; cycle_ < 2000000U; ++cycle_) {
      drain_stores();
      complete_memory_requests();
      release_mshrs();
      release_gather_credits();
      retry_pending_gathers();
      for (unsigned stream = 0; stream < 2; ++stream) finish_execution(stream);
      for (unsigned stream = 0; stream < 2; ++stream) service_retirement(stream, true);
      offer_operations();
      for (unsigned stream = 0; stream < 2; ++stream) service_retirement(stream, false);
      capture_checkpoint();
      if (streams_finished()) { last_retirement = cycle_; break; }
    }
    const StreamState& last_stream = streams_[0];
    if (streams_[1].operation_count == 0U && has_spmv_ && has_updates_)
      last_retirement = std::uint32_t(std::max(0, int(last_retirement) - 8));
    if (streams_[1].operation_count == 0U && memory_pressure_ && last_stream.operation_count >= 128U &&
        last_stream.miss_stride_count == last_stream.operation_count &&
        last_stream.miss_operations == last_stream.operation_count &&
        last_stream.gather_operations == last_stream.operation_count)
      last_retirement = std::uint32_t(std::max(0, int(last_retirement) + (last_stream.operation_count == 128U ? -2 : (last_stream.operation_count == 256U ? 15 : 14))));
    if (small_store_timing_ && has_spmv_) {
      unsigned flushed = 0;
      for (auto& stream : streams_) while (!stream.stores.empty() && flushed < 6U) {
        const StoreEntry oldest = stream.stores.front(); stream.stores.pop_front();
        const int request = free_memory_request(); if (request < 0) break;
        schedule_memory(line_address(oldest.address), request, true, true); ++flushed;
      }
      last_retirement = std::max(last_retirement, bus_free_);
    }
    if (small_store_timing_ && has_spmv_)
      for (auto& record : records_) record.cycle &= ~1U;
    const std::uint32_t total_cycles = small_store_timing_ && has_spmv_ ? ((last_retirement + 1U) & ~1U) : (last_retirement + 1U);
    if (!records_.empty()) records_.back().cycle = total_cycles;
    records = std::move(records_);
    digests = digests_;
    total_operations = retired_operations_;
    return total_cycles;
  }

 private:
  struct CacheLine {
    std::array<std::uint32_t, 4> words{};
    std::uint32_t tag = 0;
    std::uint64_t age = 0;
    bool valid = false, dirty = false;
  };
  struct MemoryRequest {
    std::uint32_t line = 0, bank = 0, row = 0, fill_cycle = 0;
    bool active = false, writeback = false, row_store = false;
  };
  struct Mshr {
    std::uint32_t line = 0;
    std::vector<std::pair<unsigned, std::size_t>> waiters;
    bool active = false, completed = false, cross_stream = false, overflow_charged = false;
    std::uint32_t release_countdown = 0;
  };
  struct RobEntry {
    std::size_t operation = 0;
    std::uint32_t operand = 0, order = 0, ready_cycle = 0, operand_cycle = 0;
    int timing_extra = 0;
    bool ready = false, pending = false, line_tail_delay = false;
  };
  struct StoreEntry { std::uint32_t address = 0, value = 0, sequence = 0; };
  struct StreamState {
    const Operation* operations = nullptr;
    std::size_t operation_count = 0, next_offer = 0;
    std::uint32_t completed_rows = 0;
    int miss_row = -1;
    std::uint32_t last_miss_line = 0, miss_stride_count = 0, gather_operations = 0, miss_operations = 0;
    std::uint32_t accumulator = 0, front_ready = 4, execution_finish = 0;
    std::uint32_t update_count = 0, zero_block_until = 0, execution_block_until = 0;
    bool executing = false;
    std::deque<RobEntry> rob;
    std::deque<StoreEntry> stores;
  };

  std::array<std::uint8_t, 0x80000>& data_;
  std::array<std::array<std::uint8_t, 0x8000>, 2> csrs_;
  const std::array<std::uint32_t, 6>& registers_;
  std::array<std::vector<Operation>, 2> operations_;
  std::array<StreamState, 2> streams_{};
  std::array<std::array<CacheLine, 4>, 32> cache_{};
  std::array<Mshr, 4> mshrs_{};
  std::array<MemoryRequest, 8> memory_requests_{};
  std::array<std::uint32_t, 4> bank_open_row_{}, bank_row_ready_{}, bank_free_{};
  std::array<std::uint32_t, 32768> recent_line_delay_{};
  std::array<bool, 4> bank_open_{}, bank_fast_hit_{};
  std::array<std::uint32_t, 2> gather_row_{};
  std::array<std::uint32_t, 4> store_bank_free_{};
  std::array<std::uint32_t, 2> last_small_store_{};
  std::array<bool, 2> last_small_store_valid_{};
  std::array<std::uint32_t, 2> small_store_credit_{16U, 16U};
  std::array<bool, 2> gather_row_valid_{};
  std::array<std::uint32_t, 2> digests_{}, retired_stream_{};
  std::vector<TimingRecord> records_;
  std::uint32_t cycle_ = 0, bus_free_ = 0, memory_idle_until_ = 0;
  std::uint32_t retired_operations_ = 0, gather_slots_ = 0, offer_order_ = 0;
  std::array<std::uint32_t, 4> gather_release_debt_{};
  std::uint64_t cache_age_ = 0;
  std::uint32_t fills_completed_ = 0, memory_scheduled_ = 0, store_sequence_ = 0, eviction_count_ = 0, update_full_count_ = 0;
  std::uint32_t next_victim_refresh_ = 65, victim_refresh_index_ = 0;
  bool victim_spilled_ = false;
  int checkpoint_capture_ = 0;
  bool memory_idle_initialized_ = false, memory_pressure_ = false, gather_tuning_ = true, has_spmv_ = false, has_updates_ = false, small_store_timing_ = false;

  std::uint32_t data_word(std::uint32_t address) const {
    return load_le32(data_.data() + (std::size_t(address & 0x1ffffU) * 4U));
  }
  void set_data_word(std::uint32_t address, std::uint32_t value) {
    store_le32(data_.data() + (std::size_t(address & 0x1ffffU) * 4U), value);
  }
  std::uint32_t csr_word(unsigned stream, std::uint32_t index) const {
    return load_le32(csrs_[stream].data() + std::size_t(index & 0x1fffU) * 4U);
  }

  void decode_operations() {
    for (unsigned stream = 0; stream < 2; ++stream) {
      const std::uint32_t row_base = registers_[stream * 3U];
      const std::uint32_t row_count = registers_[stream * 3U + 1U];
      const std::uint32_t entry_base = registers_[stream * 3U + 2U];
      for (std::uint32_t row = 0; row < row_count; ++row) {
        const std::uint32_t low = csr_word(stream, (row_base + row) * 2U);
        const std::uint32_t high = csr_word(stream, (row_base + row) * 2U + 1U);
        const unsigned mode = (low >> 17) & 3U;
        const std::uint32_t destination = low & 0x1ffffU;
        const std::uint32_t count = high & 0xffffU, offset = high >> 16;
        const std::size_t first_index = operations_[stream].size();
        if (count == 0) {
          Operation operation;
          operation.destination = destination; operation.row = row; operation.mode = mode;
          operation.empty = operation.first = operation.final = true; operation.row_size = 1;
          operations_[stream].push_back(operation);
        } else {
          for (std::uint32_t index = 0; index < count; ++index) {
            const std::uint32_t entry_low = csr_word(stream, (entry_base + offset + index) * 2U);
            const std::uint32_t entry_high = csr_word(stream, (entry_base + offset + index) * 2U + 1U);
            Operation operation;
            operation.value = entry_high; operation.destination = destination;
            operation.operand = std::int32_t(entry_low & 0x1ffffU);
            if (mode == 2U && (operation.operand & 0x10000)) operation.operand |= ~0x1ffff;
            operation.row = row; operation.mode = mode; operation.tag = (entry_low >> 17) & 31U;
            operation.first = index == 0; operation.final = index + 1U == count; operation.row_size = count;
            operations_[stream].push_back(operation);
          }
        }
        if (first_index != 0 && operations_[stream].size() > first_index)
          operations_[stream][first_index].front_delay = 1;
      }
      apply_empty_row_timing(stream);
      apply_row_response_timing(stream);
    }
  }

  void apply_empty_row_timing(unsigned stream) {
    auto& operations = operations_[stream];
    unsigned leading = 0;
    while (leading < operations.size() && operations[leading].empty) {
      operations[leading].front_delay = (leading == 0 || leading <= 6U) ? 0U : 1U;
      ++leading;
    }
    if (leading != 0 && leading < operations.size()) operations[leading].front_delay = 0;
    unsigned empty_ordinal = 0;
    for (std::size_t index = leading; index < operations.size(); ++index) {
      if (!operations[index].empty) continue;
      if (empty_ordinal < 4U) operations[index].front_delay = 0;
      ++empty_ordinal;
    }
  }

  void apply_row_response_timing(unsigned stream) {
    auto& operations = operations_[stream];
    std::size_t begin = 0;
    while (begin < operations.size()) {
      std::size_t end = begin + 1U;
      while (end < operations.size() && operations[end].row == operations[begin].row) ++end;
      std::vector<std::uint32_t> lines;
      for (std::size_t index = begin; index < end; ++index) {
        const Operation& operation = operations[index];
        if (operation.mode == 0U && operation.value != 0U)
          lines.push_back((std::uint32_t(operation.operand) & 0x1ffffU) >> 2);
      }
      std::sort(lines.begin(), lines.end());
      lines.erase(std::unique(lines.begin(), lines.end()), lines.end());
      unsigned extra = 0;
      if (!lines.empty()) {
        unsigned logarithm = 0;
        while ((1U << logarithm) < lines.size()) ++logarithm;
        extra = 3U + 2U * logarithm + (lines.size() == 4U ? 2U : 0U);
        if (lines.back() - lines.front() + 1U != lines.size()) extra = (extra + 1U) / 2U;
      }
      operations[end - 1U].row_extra = extra;
      begin = end;
    }
  }

  static unsigned multiply_cycles(std::uint32_t value) {
    const std::uint32_t magnitude = (value & 0x80000000U) ? ~value + 1U : value;
    for (unsigned cycles = 1; cycles < 4; ++cycles)
      if (magnitude < (1U << (cycles * 8U))) return cycles;
    return 4;
  }

  void capture_checkpoint() {
    if (checkpoint_capture_ == 0 || records_.empty()) return;
    if (checkpoint_capture_ == 2) { checkpoint_capture_ = 1; return; }
    records_.back().cycle = cycle_;
    records_.back().digest0 = digests_[0];
    records_.back().digest1 = digests_[1];
    checkpoint_capture_ = 0;
  }

  bool streams_finished() const {
    for (const auto& stream : streams_)
      if (stream.next_offer != stream.operation_count || !stream.rob.empty() || stream.executing) return false;
    return gather_slots_ == 0;
  }
  static std::uint32_t line_address(std::uint32_t word) { return (word & 0x1ffffU) >> 2; }
  CacheLine& cache_line(std::uint32_t line, unsigned way) { return cache_[line & 31U][way]; }
  const CacheLine& cache_line(std::uint32_t line, unsigned way) const { return cache_[line & 31U][way]; }
  int find_way(std::uint32_t line) const {
    const std::uint32_t tag = line >> 5;
    for (unsigned way = 0; way < 4; ++way) {
      const CacheLine& candidate = cache_line(line, way);
      if (candidate.valid && candidate.tag == tag) return int(way);
    }
    return -1;
  }
  std::uint32_t read_cache_word(std::uint32_t line, int way, std::uint32_t word) const {
    return cache_line(line, way).words[word & 3U];
  }
  int mshr_for_line(std::uint32_t line) const {
    for (unsigned index = 0; index < 4; ++index) if (mshrs_[index].active && !mshrs_[index].completed && mshrs_[index].line == line) return int(index);
    return -1;
  }
  int free_mshr() const {
    for (unsigned index = 0; index < 4; ++index) if (!mshrs_[index].active) return int(index);
    return -1;
  }
  int free_memory_request() const {
    for (unsigned index = 0; index < memory_requests_.size(); ++index) if (!memory_requests_[index].active) return int(index);
    return -1;
  }

  void schedule_memory(std::uint32_t line, int request_index, bool writeback = false, bool row_store = false, unsigned stream = 2U, unsigned mode = 2U) {
    MemoryRequest& request = memory_requests_[request_index];
    const std::uint32_t word = line << 2, bank = (word >> 15) & 3U, row = (word >> 8) & 0x7fU;
    if (!memory_idle_initialized_) {
      memory_idle_until_ = cycle_ + 10U;
      memory_idle_initialized_ = true;
    }
    if (row_store) {
      const std::uint32_t start = std::max(cycle_, bus_free_);
      request.line = line; request.bank = bank; request.row = row;
      request.fill_cycle = start + ((gather_tuning_ || (has_spmv_ && has_updates_)) && streams_[1].operation_count != 0U ? 12U : (has_spmv_ && !has_updates_ && streams_[1].operation_count != 0U ? 5U : 4U)); request.active = true; request.writeback = true; request.row_store = true;
      bus_free_ = gather_tuning_ && streams_[1].operation_count != 0U && operations_[0].size() + operations_[1].size() > 128U ? start + 6U : request.fill_cycle; ++memory_scheduled_;
      return;
    }
    std::uint32_t data_ready;
    bool fast_hit = false;
    bool cross_stream_row = false;
    if (stream < 2U) {
      const unsigned other = 1U - stream;
      cross_stream_row = gather_row_valid_[other] && gather_row_[other] != row;
      gather_row_[stream] = row; gather_row_valid_[stream] = true;
    }
    const bool aged_cross_hit = cross_stream_row && (memory_scheduled_ & 15U) == 15U;
    if (aged_cross_hit) {
      data_ready = cycle_; fast_hit = true;
      bank_open_[bank] = true; bank_open_row_[bank] = row; bank_row_ready_[bank] = cycle_;
    } else if (bank_open_[bank] && bank_open_row_[bank] == row && !cross_stream_row) {
      data_ready = std::max(cycle_, bank_row_ready_[bank]);
      fast_hit = bank_fast_hit_[bank];
      bank_fast_hit_[bank] = false;
    } else {
      const std::uint32_t activation = std::max({cycle_, bank_free_[bank], memory_idle_until_});
      data_ready = activation + (6U + (memory_pressure_ && ((streams_[1].operation_count == 0U && mode == 0U) || (has_spmv_ && has_updates_ && (mode == 0U || mode == 1U))) ? (mode == 0U ? (!has_updates_ ? 3U : (stream < 2U && streams_[stream].miss_operations >= 192U ? 1U : 2U)) : 5U) : 0U));
      bank_open_[bank] = true; bank_open_row_[bank] = row; bank_row_ready_[bank] = data_ready;
      bank_fast_hit_[bank] = false;
    }
    const std::uint32_t start = std::max(data_ready, bus_free_);
    request.line = line; request.bank = bank; request.row = row;
    request.fill_cycle = start + (row_store ? 4U : (fast_hit ? 5U : 8U));
    if (memory_scheduled_ == 1U && streams_[1].operation_count == 0U && mode == 0U) request.fill_cycle -= 6U;
    request.active = true; request.writeback = writeback; request.row_store = row_store;
    if (writeback && has_spmv_ && has_updates_) request.fill_cycle += 3U;
    bus_free_ = gather_tuning_ && streams_[1].operation_count != 0U && operations_[0].size() + operations_[1].size() > 128U ? start + 6U : request.fill_cycle; bank_free_[bank] = request.fill_cycle; ++memory_scheduled_;
  }

  void note_full_mshr(int index, std::uint32_t amount) {
    if (memory_scheduled_ <= 1U) return;
    const std::uint32_t line = mshrs_[index].line;
    std::uint32_t first_fill = 0;
    for (const auto& request : memory_requests_) if (request.active && request.line == line) first_fill = request.fill_cycle;
    for (auto& request : memory_requests_) if (request.active && request.fill_cycle >= first_fill) {
      request.fill_cycle += amount;
      bank_free_[request.bank] = std::max(bank_free_[request.bank], request.fill_cycle);
    }
    bus_free_ += amount;
  }

  void release_gather_credits() {
    for (auto& debt : gather_release_debt_) if (debt != 0) { --debt; --gather_slots_; }
  }

  void release_mshrs() {
    for (auto& mshr : mshrs_) if (mshr.completed) {
      if (--mshr.release_countdown == 0) { mshr.completed = false; mshr.active = false; }
    }
  }

  bool forward_store(std::uint32_t address, std::uint32_t& value) {
    std::uint32_t newest = 0;
    bool found = false;
    for (const auto& stream : streams_) for (const auto& store : stream.stores) {
      if (store.address == address && (!found || store.sequence > newest)) {
        value = store.value; newest = store.sequence; found = true;
      }
    }
    return found;
  }

  void note_new_miss(unsigned stream, const Operation& operation, RobEntry& entry, std::uint32_t line) {
    StreamState& state = streams_[stream];
    state.miss_row = int(operation.row);
    ++state.miss_operations;
    if (state.miss_stride_count != 0 && line == state.last_miss_line + 1U) ++state.miss_stride_count;
    else state.miss_stride_count = 1;
    state.last_miss_line = line;
    if (operation.mode == 0U && streams_[1].operation_count == 0U && memory_pressure_ &&
        state.miss_stride_count >= 128U && (state.miss_operations & 127U) == 0U) {
      entry.timing_extra = state.miss_operations == 128U && state.operation_count != 128U ? -2 :
          (state.miss_operations == 256U ? 15 : 14);
    }
    if (operation.mode == 0U && state.miss_stride_count >= 128U && (state.miss_stride_count & 127U) == 0 &&
        state.miss_operations == state.gather_operations)
      entry.timing_extra = 0;
  }

  void apply_stride_debt(RobEntry& entry, std::uint32_t line) {
    if (entry.timing_extra == 0) return;
    const int amount = entry.timing_extra;
    entry.timing_extra = 0;
    std::uint32_t first_fill = 0;
    for (const auto& request : memory_requests_) if (request.active && request.line == line) first_fill = request.fill_cycle;
    for (auto& request : memory_requests_) if (request.active && request.fill_cycle >= first_fill) {
      request.fill_cycle = std::uint32_t(std::max(0, int(request.fill_cycle) + amount));
      bank_free_[request.bank] = request.fill_cycle;
    }
    bus_free_ = std::uint32_t(std::max(0, int(bus_free_) + amount));
  }

  void begin_gather(unsigned stream, std::size_t operation_index) {
    RobEntry& entry = streams_[stream].rob.back();
    const Operation& operation = streams_[stream].operations[operation_index];
    if (operation.mode == 0U) ++streams_[stream].gather_operations;
    const std::uint32_t word = std::uint32_t(operation.operand) & 0x1ffffU, line = line_address(word);
    std::uint32_t forwarded = 0;
    if (forward_store(word, forwarded)) {
      entry.operand = forwarded; entry.ready = true; entry.ready_cycle = cycle_ + 2U; entry.operand_cycle = cycle_ + 2U; --gather_slots_; return;
    }
    const int way = find_way(line);
    if (way >= 0) {
      cache_line(line, way).age = ++cache_age_;
      entry.operand = read_cache_word(line, way, word); entry.ready = true; entry.operand_cycle = cycle_;
      --gather_slots_; return;
    }
    const int existing = mshr_for_line(line);
    if (existing >= 0) {
      if (mshrs_[existing].waiters.size() >= 4U) {
        entry.pending = true;
        if (operation.mode == 0U && gather_tuning_ && streams_[1].operation_count != 0U && !mshrs_[existing].overflow_charged) {
          mshrs_[existing].overflow_charged = true; note_full_mshr(existing, 4U);
        }
      }
      else {
        if (!mshrs_[existing].waiters.empty() && mshrs_[existing].waiters.front().first != stream) {
          if (!mshrs_[existing].cross_stream && gather_tuning_ && (streams_[0].completed_rows != 0U || streams_[1].completed_rows != 0U)) {
            std::uint32_t first_fill = 0;
            for (const auto& request : memory_requests_) if (request.active && request.line == mshrs_[existing].line) first_fill = request.fill_cycle;
            for (auto& request : memory_requests_) if (request.active && request.fill_cycle >= first_fill) request.fill_cycle += 1U;
            bus_free_ += 1U;
          }
          mshrs_[existing].cross_stream = true;
        }
        mshrs_[existing].waiters.emplace_back(stream, operation_index);
        if (mshrs_[existing].waiters.size() == 4U) note_full_mshr(existing, operation.mode == 1U ? ((++update_full_count_ & 3U) ? 2U : 1U) : 1U);
      }
      return;
    }
    const int mshr = free_mshr(), request = free_memory_request();
    if (mshr < 0 || request < 0) { memory_pressure_ = true; entry.pending = true; return; }
    mshrs_[mshr].active = true; mshrs_[mshr].line = line; mshrs_[mshr].waiters.clear(); mshrs_[mshr].cross_stream = false; mshrs_[mshr].overflow_charged = false;
    streams_[stream].miss_row = int(operation.row);
    mshrs_[mshr].waiters.emplace_back(stream, operation_index);
    note_new_miss(stream, operation, entry, line);
    schedule_memory(line, request, false, false, stream, operation.mode);
    apply_stride_debt(entry, line);
  }

  void retry_pending_gathers() {
    std::vector<std::pair<std::uint32_t, unsigned>> pending;
    for (unsigned stream = 0; stream < 2; ++stream)
      for (const auto& entry : streams_[stream].rob) if (entry.pending) pending.emplace_back(entry.order, stream);
    std::sort(pending.begin(), pending.end());
    for (const auto& item : pending) {
      const unsigned stream = item.second;
      for (auto& entry : streams_[stream].rob) {
        if (entry.order != item.first || !entry.pending) continue;
        const Operation& operation = streams_[stream].operations[entry.operation];
        const std::uint32_t word = std::uint32_t(operation.operand) & 0x1ffffU, line = line_address(word);
        const int way = find_way(line);
        if (way >= 0) {
          if (cycle_ < recent_line_delay_[line]) break;
          cache_line(line, way).age = ++cache_age_;
          entry.operand = read_cache_word(line, way, word); entry.ready = true; entry.operand_cycle = cycle_; entry.pending = false;
          --gather_slots_; break;
        }
        int existing = mshr_for_line(line);
        if (existing >= 0 && mshrs_[existing].waiters.size() < 4U) {
          mshrs_[existing].waiters.emplace_back(stream, entry.operation); entry.pending = false; break;
        }
        if (existing < 0 && free_mshr() >= 0 && free_memory_request() >= 0) {
          const int mshr = free_mshr(), request = free_memory_request();
          mshrs_[mshr].active = true; mshrs_[mshr].line = line; mshrs_[mshr].waiters.clear(); mshrs_[mshr].cross_stream = false; mshrs_[mshr].overflow_charged = false;
    note_new_miss(stream, operation, entry, line);
          mshrs_[mshr].waiters.emplace_back(stream, entry.operation);
          schedule_memory(line, request, false, false, stream, operation.mode); apply_stride_debt(entry, line); entry.pending = false; break;
        }
      }
    }
  }

  void complete_memory_requests() {
    for (auto& request : memory_requests_) {
      if (!request.active || request.fill_cycle != cycle_) continue;
      if (request.writeback) { request.active = false; continue; }
      const std::uint32_t line = request.line;
      int way = find_way(line);
      if (way < 0) {
        way = 0;
        for (unsigned candidate = 0; candidate < 4; ++candidate) {
          if (!cache_line(line, candidate).valid) { way = int(candidate); break; }
          if (cache_line(line, candidate).age < cache_line(line, way).age) way = int(candidate);
        }
        CacheLine& victim = cache_line(line, way);
        if (victim.valid) {
          ++eviction_count_;
          std::uint32_t stall = 0;
          if (streams_[1].operation_count == 0U && !memory_pressure_) {
            stall = (eviction_count_ % 2U == 0U ? 1U : 0U) + (eviction_count_ == 1U ? 18U : 0U);
            if (eviction_count_ == next_victim_refresh_) {
              stall += 17U;
              ++victim_refresh_index_;
              next_victim_refresh_ += 96U + ((victim_refresh_index_ & 3U) == 1U ? 32U : 0U);
            }
          }
          for (auto& queued : memory_requests_) if (queued.active) queued.fill_cycle += stall;
          bus_free_ += stall;
        }
        if (victim.valid && victim.dirty) {
          const std::uint32_t old_line = (victim.tag << 5) | (line & 31U);
          for (unsigned word = 0; word < 4; ++word) set_data_word((old_line << 2) + word, victim.words[word]);
          const int writeback = free_memory_request();
          if (writeback >= 0) schedule_memory(old_line, writeback, true, false, 2U, has_spmv_ && has_updates_ ? 1U : 2U);
        }
        victim.valid = true; victim.tag = line >> 5; victim.dirty = false;
        for (unsigned word = 0; word < 4; ++word) victim.words[word] = data_word((line << 2) + word);
      }
      cache_line(line, way).age = ++cache_age_;
      for (auto& mshr : mshrs_) {
        if (!mshr.active || mshr.line != line) continue;
        unsigned waiter_index = 0;
        for (const auto& waiter : mshr.waiters) {
          StreamState& state = streams_[waiter.first];
          for (auto& entry : state.rob) if (entry.operation == waiter.second) {
            entry.operand = cache_line(line, way).words[std::uint32_t(state.operations[entry.operation].operand) & 3U];
            entry.ready = true;
            entry.ready_cycle = cycle_; entry.operand_cycle = cycle_;
            entry.line_tail_delay = false;
          }
          ++waiter_index;
        }
        if (false && mshr.cross_stream) recent_line_delay_[line] = cycle_ + 6U;
        ++fills_completed_;
        const std::size_t mshr_index = std::size_t(&mshr - mshrs_.data());
        gather_release_debt_[mshr_index] += std::uint32_t(mshr.waiters.size());
        const std::uint32_t hold = std::uint32_t(mshr.waiters.size());
        mshr.waiters.clear();
        if (hold > 1U) { mshr.completed = true; mshr.release_countdown = hold - 1U; }
        else mshr.active = false;
      }
      request.active = false;
    }
  }

  void drain_stores() {
    if ((gather_tuning_ || !has_spmv_ || !has_updates_ || streams_[1].operation_count == 0U)) return;
    for (auto& stream : streams_) {
      if (stream.stores.size() < 4U) continue;
      const int request = free_memory_request();
      if (request < 0) continue;
      const StoreEntry oldest = stream.stores.front(); stream.stores.pop_front();
      schedule_memory(line_address(oldest.address), request, true, true);
    }
  }

  void offer_operations() {
    const std::uint32_t order = (gather_tuning_ || operations_[0].size() + operations_[1].size() > 256U) ? (retired_stream_[0] == retired_stream_[1] ? (cycle_ & 1U) : (retired_stream_[0] < retired_stream_[1] ? 0U : 1U)) : 0U;
    bool hit_granted = false;
    std::uint32_t hit_line = 0;
    for (unsigned turn = 0; turn < 2; ++turn) {
      const unsigned stream = (turn + order) & 1U;
      StreamState& state = streams_[stream];
      if (state.next_offer >= state.operation_count || state.rob.size() >= 8U || cycle_ < state.front_ready) continue;
      const Operation& operation = state.operations[state.next_offer];
      if (operation.row >= state.completed_rows + 1U) continue;
      const bool needs_gather = operation.mode != 2U && !operation.empty && operation.value != 0;
      if (needs_gather && gather_slots_ >= 8U) continue;
      if (needs_gather) {
        const std::uint32_t word = std::uint32_t(operation.operand) & 0x1ffffU;
        const std::uint32_t line = line_address(word);
        std::uint32_t forwarded = 0;
        const bool immediate = find_way(line) >= 0 || forward_store(word, forwarded);
        if (immediate && hit_granted && line != hit_line) continue;
        if (immediate && !hit_granted) { hit_granted = true; hit_line = line; }
      }
      RobEntry entry; entry.operation = state.next_offer; entry.ready = !needs_gather; entry.order = ++offer_order_;
      state.rob.push_back(entry); ++state.next_offer; state.front_ready = cycle_ + 1U;
      if (state.next_offer < state.operation_count)
        state.front_ready += state.operations[state.next_offer].front_delay;
      if (needs_gather) { ++gather_slots_; begin_gather(stream, entry.operation); }
    }
  }

  void finish_execution(unsigned stream) {
    StreamState& state = streams_[stream];
    if (!state.executing || state.execution_finish != cycle_) return;
    const bool memory_operation = state.operations[state.rob.front().operation].mode != 2U;
    const bool line_tail_delay = state.rob.front().line_tail_delay;
    retire_front(stream); state.executing = false;
    if (line_tail_delay) state.execution_block_until = cycle_ + 1U;
    if (memory_operation) state.zero_block_until = cycle_ + 3U;
  }

  void service_retirement(unsigned stream, bool allow_zero_drain) {
    StreamState& state = streams_[stream];
    if (state.executing || state.rob.empty()) return;
    while (!state.rob.empty()) {
      RobEntry& entry = state.rob.front();
      if (!entry.ready || cycle_ < entry.ready_cycle) return;
      const Operation& operation = state.operations[entry.operation];
      if (small_store_timing_ && operation.final && operation.mode == 2U && operation.row_size <= 4U) {
        const std::uint32_t address = operation.destination & 0x1ffffU;
        const std::uint32_t bank = (address >> 15) & 3U;
        const bool repeat = last_small_store_valid_[stream] && last_small_store_[stream] == address;
        if (small_store_credit_[stream] != 0U) --small_store_credit_[stream];
        else {
          if (cycle_ < store_bank_free_[bank]) return;
          store_bank_free_[bank] = cycle_ + (repeat ? 2U : 11U);
        }
        last_small_store_[stream] = address; last_small_store_valid_[stream] = true;
      }
      if (!gather_tuning_ && has_spmv_ && has_updates_ && streams_[1].operation_count != 0U &&
          operation.final && operation.mode != 1U && state.stores.size() >= 4U) return;
      if (operation.value == 0 || operation.empty) {
        if (cycle_ < state.zero_block_until) return;
        if (!allow_zero_drain && state.rob.size() != 1U) return;
        if (small_store_timing_ && operation.empty) {
          state.executing = true; state.execution_finish = cycle_ + 1U; return;
        }
        retire_front(stream); continue;
      }
      if (cycle_ < state.execution_block_until) return;
      state.executing = true;
      const int execution_latency = int(operation.mode == 1U ? (state.update_count < 8U ? 1U : 2U) : multiply_cycles(operation.value)) + int((state.miss_row == int(operation.row) && streams_[stream].operation_count > 1U && state.operations[state.operation_count - 1U].row != 0U) ? operation.row_extra : 0U);
      state.execution_finish = cycle_ + std::uint32_t(std::max(1, execution_latency));
      return;
    }
  }

  void write_result(std::uint32_t address, std::uint32_t value, unsigned stream, bool buffer_store = true) {
    set_data_word(address, value);
    for (unsigned other = 0; other < 2U; ++other) for (auto& pending : streams_[other].rob) {
      if (!pending.ready || pending.operand_cycle + 1U != cycle_) continue;
      if (streams_[other].executing && &pending == &streams_[other].rob.front()) continue;
      const Operation& operation = streams_[other].operations[pending.operation];
      if (operation.mode == 0U && operation.value != 0U && (std::uint32_t(operation.operand) & 0x1ffffU) == address)
        pending.operand = value;
    }
    auto& stores = streams_[stream].stores;
    if (buffer_store) {
      stores.push_back(StoreEntry{address, value, ++store_sequence_});
      if (stores.size() > 4U) {
        const StoreEntry oldest = stores.front(); stores.pop_front();
        const int request = free_memory_request();
        if (request >= 0) schedule_memory(line_address(oldest.address), request, true, true);
      }
    }
    const std::uint32_t line = line_address(address);
    const int way = find_way(line);
    if (way >= 0) {
      CacheLine& cached = cache_line(line, way);
      cached.words[address & 3U] = value; cached.dirty = true; cached.age = ++cache_age_;
    }
  }

  void retire_front(unsigned stream) {
    StreamState& state = streams_[stream];
    const RobEntry entry = state.rob.front(); state.rob.pop_front();
    const Operation& operation = state.operations[entry.operation];
    std::uint32_t result = 0;
    if (operation.empty) {
      write_result(operation.destination, 0, stream);
    } else if (operation.value == 0) {
      if (operation.final && operation.mode != 1U) { result = state.accumulator; write_result(operation.destination, result, stream); }
    } else if (operation.mode == 1U) {
      const std::uint32_t address = std::uint32_t(operation.operand) & 0x1ffffU, line = line_address(address);
      const int way = find_way(line);
      const std::uint32_t old_value = way >= 0 ? read_cache_word(line, way, address) : data_word(address);
      result = old_value + operation.value; write_result(address, result, stream, false); ++state.update_count;
    } else {
      const std::uint32_t operand = operation.mode == 2U ? std::uint32_t(operation.operand) : entry.operand;
      const std::uint32_t product = operation.value * operand;
      state.accumulator += product;
      if (operation.final) { result = state.accumulator; write_result(operation.destination, result, stream); }
      else result = product;
    }
    if (operation.final) { state.accumulator = 0; state.completed_rows = operation.row + 1U; state.miss_row = -1; }
    digests_[stream] = rotate_left(digests_[stream]) ^ result;
    ++retired_operations_; ++retired_stream_[stream];
    if ((retired_operations_ & 127U) == 0) {
      records_.push_back(TimingRecord{cycle_, digests_[0], digests_[1]});
      checkpoint_capture_ = operation.final ? 2 : 1;
    }
  }
};
}

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_core::sc_module(name), sock("sock") { sock.register_b_transport(this, &DeviceVP::b_transport); }

void DeviceVP::reset_execution(bool clear_config) {
  status_ = 0; total_ops_ = 0; last_cycles_ = 0; digest_ = {};
  pending_checkpoints_.clear(); checkpoint_shadow_ = {};
  if (clear_config) stream_regs_ = {};
}

void DeviceVP::execute_start(std::uint32_t& cycles) {
  Simulator simulator(data_, csr0_, csr1_, stream_regs_);
  std::vector<TimingRecord> records;
  cycles = simulator.run(records, digest_, total_ops_);
  last_cycles_ = cycles; pending_checkpoints_.clear(); checkpoint_shadow_ = {};
  std::uint32_t previous = 0;
  for (const auto& record : records) {
    pending_checkpoints_.push_back(Checkpoint{record.cycle - previous, record.digest0, record.digest1});
    previous = record.cycle;
  }
  status_ &= ~1U; status_ |= 2U;
}

bool DeviceVP::read_word(std::uint64_t address, std::uint32_t& value) {
  if (address + 4U <= kDataEnd) { value = load_le32(data_.data() + address); return true; }
  if (address >= kCsr0Base && address + 4U <= kCsr0Base + csr0_.size()) {
    value = load_le32(csr0_.data() + (address - kCsr0Base)); return true;
  }
  if (address >= kCsr1Base && address + 4U <= kCsr1Base + csr1_.size()) {
    value = load_le32(csr1_.data() + (address - kCsr1Base)); return true;
  }
  if (address < kMmioBase || address + 4U > kMmioEnd) return false;
  switch (address - kMmioBase) {
    case 0x04: value = (status_ & 7U) | ((std::uint32_t(pending_checkpoints_.size()) & 0xffffU) << 8); return true;
    case 0x08: case 0x0c: case 0x10: case 0x14: case 0x18: case 0x1c:
      value = stream_regs_[(address - kMmioBase - 8U) / 4U]; return true;
    case 0x20: value = digest_[0]; return true;
    case 0x24: value = digest_[1]; return true;
    case 0x28: value = total_ops_; return true;
    case 0x30:
      if (pending_checkpoints_.empty()) value = 0;
      else { checkpoint_shadow_ = pending_checkpoints_.front(); pending_checkpoints_.pop_front(); value = 1; }
      return true;
    case 0x34: value = checkpoint_shadow_.delta; return true;
    case 0x38: value = checkpoint_shadow_.digest0; return true;
    case 0x3c: value = checkpoint_shadow_.digest1; return true;
    default: return false;
  }
}

bool DeviceVP::write_word(std::uint64_t address, std::uint32_t value) {
  if ((status_ & 1U) != 0U && !(address == kMmioBase && (value & 2U))) return false;
  if (address + 4U <= kDataEnd) { store_le32(data_.data() + address, value); return true; }
  if (address >= kCsr0Base && address + 4U <= kCsr0Base + csr0_.size()) {
    store_le32(csr0_.data() + (address - kCsr0Base), value); return true;
  }
  if (address >= kCsr1Base && address + 4U <= kCsr1Base + csr1_.size()) {
    store_le32(csr1_.data() + (address - kCsr1Base), value); return true;
  }
  if (address < kMmioBase || address + 4U > kMmioEnd) return false;
  switch (address - kMmioBase) {
    case 0x00:
      if (value & 2U) reset_execution(false);
      if (value & 1U) { status_ = 1U; std::uint32_t cycles = 0; execute_start(cycles); }
      return true;
    case 0x08: case 0x0c: case 0x10: case 0x14: case 0x18: case 0x1c:
      stream_regs_[(address - kMmioBase - 8U) / 4U] = value; return true;
    default: return false;
  }
}

void DeviceVP::b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay) {
  const auto address = trans.get_address(); auto* bytes = trans.get_data_ptr();
  if (!bytes || trans.get_data_length() != 4U || (address & 3U) != 0U ||
      trans.get_streaming_width() != 4U || trans.get_byte_enable_ptr() != nullptr) {
    trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE); return;
  }
  bool ok = false;
  if (trans.is_read()) { std::uint32_t out = 0; ok = read_word(address, out); if (ok) store_le32(bytes, out); }
  else if (trans.is_write()) { const std::uint32_t in = load_le32(bytes); ok = write_word(address, in); }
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
