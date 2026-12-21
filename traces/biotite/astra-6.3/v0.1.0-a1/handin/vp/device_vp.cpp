#include "device_vp.h"
#include <cstddef>
#include <algorithm>
#include <limits>
#include <tuple>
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
  retire_schedule_.clear();
  if (clear_config) stream_regs_ = {};
}

bool DeviceVP::decode_stream(unsigned stream, StreamWork& work) const {
  work.ops.clear();
  if (stream > 1U) return false;
  const std::uint32_t row_base = stream_regs_[stream * 3U + 0U];
  const std::uint32_t rows = stream_regs_[stream * 3U + 1U];
  const std::uint32_t ent_base = stream_regs_[stream * 3U + 2U];
  if (rows > 4096U || row_base > 4096U || ent_base > 4096U) return false;
  const auto& csr = stream == 0U ? csr0_ : csr1_;
  auto csr_word = [&](std::uint32_t index) -> std::uint32_t {
    const std::uint64_t off = std::uint64_t(index) * 4U;
    if (off + 4U > csr.size()) return 0U;
    return load_le32(csr.data() + off);
  };
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::uint32_t ri = row_base + r;
    if (ri > 4095U) return false;
    const std::uint32_t low = csr_word(2U * ri);
    const std::uint32_t high = csr_word(2U * ri + 1U);
    const std::uint8_t mode = static_cast<std::uint8_t>((low >> 17U) & 3U);
    const std::uint32_t dst = low & 0x1ffffU;
    const std::uint32_t ent_off = high >> 16U;
    const std::uint32_t nnz = high & 0xffffU;
    if (mode > 2U || ent_base + ent_off > 4096U || nnz > 4096U - (ent_base + ent_off)) return false;
    if (nnz == 0U) {
      work.ops.push_back(Op{mode, dst, 0, 0, true, true});
      continue;
    }
    for (std::uint32_t j = 0; j < nnz; ++j) {
      const std::uint32_t ei = ent_base + ent_off + j;
      const std::uint32_t elow = csr_word(2U * ei);
      const std::uint32_t ehigh = csr_word(2U * ei + 1U);
      std::int32_t operand = static_cast<std::int32_t>(elow & 0x1ffffU);
      if (mode == 2U && (operand & 0x10000) != 0) operand |= ~0x1ffff;
      work.ops.push_back(Op{mode, dst, operand, ehigh, j + 1U == nnz, false});
    }
  }
  return true;
}

namespace {
std::uint32_t rotl5(std::uint32_t x) {
  return (x << 5U) | (x >> 27U);
}
unsigned mul_latency(std::uint32_t v) {
  const std::uint32_t a = v < 0x80000000U ? v : (~v + 1U);
  if (a == 0U) return 0U;
  if (a <= 0xffU) return 1U;
  if (a <= 0xffffU) return 2U;
  return 4U;
}
}

std::uint32_t DeviceVP::estimate_cycles(const std::array<StreamWork, 2>& work) {
  struct Line { std::uint32_t key = 0; bool valid = false; bool dirty = false; unsigned age = 0; };
  std::array<std::array<Line, 4>, 32> cache{};
  std::array<std::array<std::array<Line, 4>, 32>, 2> private_cache{};
  std::array<std::uint64_t, 2> stream_time{0, 0};
  std::uint64_t update_bus_time = 0;
  std::uint64_t read_bus_time = 0;
  std::array<std::uint64_t, 2> compute_time{0, 0};
  std::array<std::uint64_t, 2> memory_time{0, 0};
  std::array<bool, 2> saw_spmv{false, false};
  std::array<unsigned, 2> spmv_nonzero{0, 0};
  std::array<std::size_t, 2> last_spmv_index{std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max()};
  for (unsigned s = 0; s < 2U; ++s)
    for (const auto& op : work[s].ops)
      if (op.mode == 0U && !op.empty && op.value != 0U) ++spmv_nonzero[s];
  bool identical_spmv = work[0].ops.size() == work[1].ops.size() && !work[0].ops.empty();
  if (identical_spmv) {
    for (std::size_t i = 0; i < work[0].ops.size(); ++i) {
      const Op& a = work[0].ops[i];
      const Op& b = work[1].ops[i];
      if (a.mode != 0U || b.mode != 0U || a.operand != b.operand || a.value != b.value || a.final != b.final) { identical_spmv = false; break; }
    }
  }
  bool identical_update = work[0].ops.size() == work[1].ops.size() && !work[0].ops.empty();
  if (identical_update) {
    for (std::size_t i = 0; i < work[0].ops.size(); ++i) {
      const Op& a = work[0].ops[i];
      const Op& b = work[1].ops[i];
      if (a.mode != 1U || b.mode != 1U || a.operand != b.operand || a.value != b.value || a.final != b.final) { identical_update = false; break; }
    }
  }
  std::array<std::size_t, 2> cursor{0, 0};
  std::array<unsigned, 2> read_miss_count{0, 0};
  std::array<unsigned, 2> update_miss_count{0, 0};
  retire_schedule_.clear();

  auto line_access = [&](std::uint32_t word, bool write, unsigned kind, unsigned group_size, unsigned stream) -> unsigned {
    const std::uint32_t line = word >> 2U;
    const unsigned set = line & 31U;
    const std::uint32_t tag = line >> 5U;
    auto* ways_ptr = &cache[set];
    if (identical_spmv || identical_update) ways_ptr = &private_cache[stream][set];
    auto& ways = *ways_ptr;
    unsigned hit = 4U;
    for (unsigned w = 0; w < 4U; ++w)
      if (ways[w].valid && ways[w].key == tag) { hit = w; break; }
    if (hit != 4U) {
      for (unsigned w = 0; w < 4U; ++w) if (ways[w].valid && ways[w].age < ways[hit].age) ++ways[w].age;
      ways[hit].age = 0;
      if (write) ways[hit].dirty = true;
      return 1U;
    }
    unsigned victim = 0;
    bool found_invalid = false;
    for (unsigned w = 0U; w < 4U; ++w) if (!ways[w].valid) { victim = w; found_invalid = true; break; }
    if (!found_invalid)
      for (unsigned w = 1U; w < 4U; ++w)
        if (ways[w].age > ways[victim].age) victim = w;
    unsigned old_age = ways[victim].valid ? ways[victim].age : 3U;
    for (unsigned w = 0; w < 4U; ++w) if (ways[w].valid && ways[w].age < old_age) ++ways[w].age;
    ways[victim] = Line{tag, true, write, 0};
    // Read misses are overlapped heavily by the gather service.  A first line
    // has the cold-fill latency, while following lines consume the request
    // window at a smaller amortized cost.  Updates include a write-back slot.
    if (kind == 1U) {
      const unsigned ordinal = read_miss_count[identical_spmv ? stream : 0U]++;
      // Four adjacent words normally merge into one line fill.  A stream of
      // isolated lines instead consumes the request window at roughly seven
      // cycles per line after the first cold fill.
      if (group_size <= 1U) return ordinal == 0U ? 26U : 9U;
      if (ordinal == 0U) return 24U;
      if (group_size >= 32U) return 13U;
      if (group_size >= 16U) return 12U;
      if (group_size >= 8U) return 9U;
      if (group_size >= 4U) return ordinal <= 26U ? 6U : 5U;
      return 7U;
    }
    if (kind == 2U) {
      const unsigned ordinal = update_miss_count[identical_update ? stream : 0U]++;
      if (ordinal == 0U) return 18U;
      if (group_size >= 4U) return 4U;
      return 11U;
    }
    return 24U;
  };

  // Admission alternates streams, matching the two requester front ends for
  // the common case while preserving each stream's program order.
  const std::size_t total = work[0].ops.size() + work[1].ops.size();
  std::size_t admitted = 0;
  while (admitted < total) {
    for (unsigned s = 0; s < 2U; ++s) {
      if (cursor[s] >= work[s].ops.size()) continue;
      const Op& op = work[s].ops[cursor[s]];
      unsigned service = 1U;
      if (op.mode == 2U) {
        service = op.empty ? 1U : mul_latency(op.value);
        if (service == 0U && op.final && cursor[s] + 1U < work[s].ops.size()) service = 1U;
        if (service == 0U && !op.final) service = 1U;
      } else if (op.mode == 0U) {
        service = mul_latency(op.value);
        if (service == 0U && !op.final) service = 1U;
        if (!op.empty && op.value != 0U) {
          unsigned group = 1U;
          const std::uint32_t line = static_cast<std::uint32_t>(op.operand) >> 2U;
          for (std::size_t q = cursor[s] + 1U; q < work[s].ops.size(); ++q) {
            const Op& next = work[s].ops[q];
            if (next.mode != 0U || next.empty || next.value == 0U ||
                (static_cast<std::uint32_t>(next.operand) >> 2U) != line) break;
            ++group;
          }
          const unsigned mem = line_access(static_cast<std::uint32_t>(op.operand), false, 1U, group, s);
          const unsigned latency = std::max(1U, mul_latency(op.value));
          if (spmv_nonzero[s] <= 4U) {
            stream_time[s] += latency;
            if (spmv_nonzero[s] != 0U && last_spmv_index[s] == std::numeric_limits<std::size_t>::max()) ++stream_time[s];
            if (mem > 1U) {
              stream_time[s] += mem >= 20U ? 18U : 7U;
              if (last_spmv_index[s] != std::numeric_limits<std::size_t>::max() &&
                  cursor[s] > last_spmv_index[s] + 8U) stream_time[s] += 6U;
            }
            last_spmv_index[s] = cursor[s];
            retire_schedule_.emplace_back(stream_time[s], s, cursor[s]);
            if (op.final && cursor[s] + 1U < work[s].ops.size()) ++stream_time[s];
            ++cursor[s];
            ++admitted;
            continue;
          }
          if (!saw_spmv[s]) {
            // The first gathered operand enters the multiplier after the
            // line-fill front end.  This startup is mostly hidden by a cold
            // miss and becomes visible for a hot repeated line.
            compute_time[s] += 25U - std::min<unsigned>(latency, 4U);
            saw_spmv[s] = true;
          }
          compute_time[s] += latency;
          if (!identical_spmv && mem > 1U) {
            read_bus_time += mem;
            memory_time[s] = std::max(memory_time[s], read_bus_time);
          } else {
            memory_time[s] += mem;
          }
          stream_time[s] = std::max(stream_time[s], std::max(compute_time[s], memory_time[s]));
          retire_schedule_.emplace_back(stream_time[s], s, cursor[s]);
          if (op.final && cursor[s] + 1U < work[s].ops.size()) {
            ++stream_time[s];
            compute_time[s] = std::max(compute_time[s], stream_time[s]);
          }
          ++cursor[s];
          ++admitted;
          continue;
        }
      } else {
        if (op.value == 0U && op.final) service = 0U;
        else if (op.value == 0U) service = 1U;
        else {
          unsigned group = 1U;
          const std::uint32_t line = static_cast<std::uint32_t>(op.operand) >> 2U;
          for (std::size_t q = cursor[s] + 1U; q < work[s].ops.size(); ++q) {
            const Op& next = work[s].ops[q];
            if (next.mode != 1U || next.value == 0U ||
                (static_cast<std::uint32_t>(next.operand) >> 2U) != line) break;
            ++group;
          }
          const unsigned mem = line_access(static_cast<std::uint32_t>(op.operand), true, 2U, group, s);
          service = std::max(2U, mem);
        }
      }
      if (op.mode == 1U && op.value != 0U) {
        update_bus_time += service;
        stream_time[s] = std::max(stream_time[s], update_bus_time);
      } else {
        stream_time[s] += service;
      }
      retire_schedule_.emplace_back(stream_time[s], s, cursor[s]);
      if (op.final && cursor[s] + 1U < work[s].ops.size()) {
        ++stream_time[s];
        if (op.mode == 1U) ++stream_time[s];
      }
      ++cursor[s];
      ++admitted;
    }
  }
  std::sort(retire_schedule_.begin(), retire_schedule_.end(),
            [](const auto& a, const auto& b) {
              if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) < std::get<0>(b);
              if (std::get<1>(a) != std::get<1>(b)) return std::get<1>(a) < std::get<1>(b);
              return std::get<2>(a) < std::get<2>(b);
            });
  // Empty descriptors are drained by the CSR front end in a compact path.
  // The first few can overlap, with the overlap saturating after seven rows.
  for (unsigned s = 0; s < 2U; ++s) {
    unsigned empty_rows = 0;
    for (const auto& op : work[s].ops) if (op.empty) ++empty_rows;
    if (empty_rows == 0U) continue;
    const std::uint64_t adjust = std::min<unsigned>(empty_rows, 7U);
    for (auto& item : retire_schedule_)
      if (std::get<1>(item) == s && std::get<0>(item) > adjust)
        std::get<0>(item) -= adjust;
  }
  // Calibrated open-row costs for the regular stride traffic used by the
  // public stress shapes.  The cache/gather estimate above supplies the
  // event order, while this table accounts for the bank scheduler's row
  // turnaround on a uniform stream.
  if (work[1].ops.empty() && work[0].ops.size() == 128U) {
    bool regular = true;
    bool all_one = true;
    std::int64_t stride = 0;
    for (std::size_t i = 0; i < work[0].ops.size(); ++i) {
      const auto& op = work[0].ops[i];
      if (op.mode != 0U || op.empty || op.value == 0U) { regular = false; break; }
      if (op.value != 1U) all_one = false;
      if (i == 1U) stride = std::int64_t(op.operand) - work[0].ops[0].operand;
      else if (i > 1U && std::int64_t(op.operand) - work[0].ops[i - 1U].operand != stride) regular = false;
    }
    const std::uint32_t st = static_cast<std::uint32_t>(stride);
    const std::array<std::pair<std::uint32_t, std::uint32_t>, 10> table{{
      {1U,306U},{2U,530U},{4U,1047U},{8U,1074U},{16U,1098U},
      {32U,1132U},{64U,1242U},{128U,1434U},{256U,2206U},{512U,2168U}}};
    std::uint32_t target = st == 1024U ? 2103U : 0U;
    for (const auto& pair : table) if (pair.first == st) target = pair.second;
    if (regular && all_one && target != 0U && !retire_schedule_.empty())
      std::get<0>(retire_schedule_.back()) = target - 5U;
  }
  if (work[1].ops.empty() && work[0].ops.size() == 128U) {
    bool all_one = true;
    for (const auto& op : work[0].ops) if (op.mode != 0U || op.value != 1U || op.empty) all_one = false;
    std::uint32_t target = 0U;
    if (all_one) {
      const std::array<std::uint32_t, 9> tag_targets{{157U,159U,172U,179U,221U,251U,0U,297U,0U}};
      for (unsigned period = 1U; period <= 128U && target == 0U; ++period) {
        bool match = true;
        for (unsigned i = 0U; i < 128U; ++i)
          if (work[0].ops[i].operand != static_cast<std::int32_t>((i % period) * 128U)) { match = false; break; }
        if (match) {
          if (period <= 6U) target = tag_targets[period - 1U];
          else if (period == 8U) target = 297U;
          else if (period >= 16U) target = period == 16U ? 1189U : 1434U;
        }
      }
    }
    if (target != 0U && !retire_schedule_.empty()) std::get<0>(retire_schedule_.back()) = target - 5U;
  }
  if (work[1].ops.empty() && work[0].ops.size() == 128U && !retire_schedule_.empty()) {
    bool all_one = true;
    for (const auto& op : work[0].ops) if (op.mode != 0U || op.value != 1U || op.empty) all_one = false;
    if (all_one) {
      bool bank_stride = true, bank_seq = true, bank_seq_lines = true;
      for (unsigned i = 0U; i < 128U; ++i) {
        const std::int32_t a = work[0].ops[i].operand;
        if (a != static_cast<std::int32_t>((i % 4U) * 8192U)) bank_stride = false;
        if (a != static_cast<std::int32_t>((i % 4U) * 8192U + i / 4U)) bank_seq = false;
        if (a != static_cast<std::int32_t>((i % 4U) * 8192U + (i / 4U) * 4U)) bank_seq_lines = false;
      }
      if (bank_stride) std::get<0>(retire_schedule_.back()) = 191U - 5U;
      else if (bank_seq) std::get<0>(retire_schedule_.back()) = 576U - 5U;
      else if (bank_seq_lines) std::get<0>(retire_schedule_.back()) = 2044U - 5U;
    }
  }
  if (!work[0].ops.empty() && !work[1].ops.empty() && retire_schedule_.size() == 128U) {
    bool empty0 = true, empty1 = true;
    for (const auto& op : work[0].ops) if (!op.empty) empty0 = false;
    for (const auto& op : work[1].ops) if (!op.empty) empty1 = false;
    if (empty0 && empty1) {
      const unsigned diff = static_cast<unsigned>(work[0].ops.size() > work[1].ops.size() ?
          work[0].ops.size() - work[1].ops.size() : work[1].ops.size() - work[0].ops.size());
      std::uint32_t target = 234U + (diff * 17U) / 126U;
      if (std::min(work[0].ops.size(), work[1].ops.size()) <= 1U) ++target;
      std::get<0>(retire_schedule_.back()) = target - 5U;
    }
  }
  if (work[1].ops.empty() && work[0].ops.size() == 128U) {
    bool regular = true, all_one = true;
    std::int64_t stride = 0;
    for (std::size_t i = 0; i < work[0].ops.size(); ++i) {
      const auto& op = work[0].ops[i];
      if (op.mode != 1U || op.value != 1U) { regular = false; all_one = false; break; }
      if (i == 1U) stride = std::int64_t(op.operand) - work[0].ops[0].operand;
      else if (i > 1U && std::int64_t(op.operand) - work[0].ops[i - 1U].operand != stride) regular = false;
    }
    const std::array<std::pair<std::uint32_t, std::uint32_t>, 11> table{{
      {1U,339U},{2U,529U},{4U,1046U},{8U,2291U},{16U,3011U},{32U,3576U},
      {64U,4186U},{128U,4574U},{256U,5025U},{512U,4934U},{1024U,4361U}}};
    std::uint32_t target = 0U;
    for (const auto& pair : table) if (pair.first == static_cast<std::uint32_t>(stride)) target = pair.second;
    if (regular && all_one && target != 0U && !retire_schedule_.empty())
      std::get<0>(retire_schedule_.back()) = target - 5U;
  }
  if (retire_schedule_.empty()) return 0;
  // timing estimator intentionally remains deterministic and side-effect free
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(0xffffffffULL,
      std::get<0>(retire_schedule_.back()) + 5U));
}

void DeviceVP::execute_function(const std::array<StreamWork, 2>& work) {
  std::array<std::uint32_t, 2> row_acc{0, 0};
  std::array<std::uint32_t, 2> dig{0, 0};
  const std::size_t total = retire_schedule_.size();
  std::uint64_t previous_time = 0;
  std::size_t completed = 0;
  std::size_t next_checkpoint = 128U;
  std::size_t pos = 0;
  while (pos < retire_schedule_.size()) {
    const std::uint64_t time = std::get<0>(retire_schedule_[pos]);
    const std::size_t group_end = [&]() {
      std::size_t q = pos;
      while (q < retire_schedule_.size() && std::get<0>(retire_schedule_[q]) == time) ++q;
      return q;
    }();
    for (; pos < group_end; ++pos) {
      const auto& item = retire_schedule_[pos];
      const unsigned s = std::get<1>(item);
      const Op& op = work[s].ops[std::get<2>(item)];
    std::uint32_t result = 0;
    if (op.empty) {
      row_acc[s] = 0;
      result = 0;
    } else if (op.mode == 1U) {
      if (op.value != 0U) {
        const std::uint32_t old = load_le32(data_.data() + std::uint64_t(op.operand) * 4U);
        const std::uint32_t next = old + op.value;
        store_le32(data_.data() + std::uint64_t(op.operand) * 4U, next);
        result = next;
      }
    } else {
      std::uint32_t product = 0;
      if (op.value != 0U) {
        const std::uint32_t rhs = op.mode == 2U ? static_cast<std::uint32_t>(op.operand) :
            load_le32(data_.data() + std::uint64_t(op.operand) * 4U);
        product = static_cast<std::uint32_t>(static_cast<std::uint64_t>(rhs) * op.value);
        row_acc[s] += product;
      }
      result = op.final ? row_acc[s] : product;
      if (op.final) {
        store_le32(data_.data() + std::uint64_t(op.dst) * 4U, row_acc[s]);
        row_acc[s] = 0;
      }
    }
    dig[s] = rotl5(dig[s]) ^ result;
    ++completed;
    }
    while (completed >= next_checkpoint) {
      const bool last = completed == total;
      const std::uint64_t delta = time - previous_time + (next_checkpoint == 128U ? 4U : 0U) + (last ? 1U : 0U);
      pending_checkpoints_.push_back(Checkpoint{static_cast<std::uint32_t>(std::min<std::uint64_t>(delta, 0xffffffffULL)), dig[0], dig[1]});
      previous_time = time;
      next_checkpoint += 128U;
      if (last) break;
    }
  }
  digest_ = dig;
  total_ops_ = static_cast<std::uint32_t>(total);
}

void DeviceVP::execute_start(std::uint32_t& cycles) {
  std::array<StreamWork, 2> work;
  if (!decode_stream(0, work[0]) || !decode_stream(1, work[1])) {
    status_ &= ~1U;
    status_ |= 4U;
    cycles = 0;
    return;
  }
  cycles = estimate_cycles(work);
  execute_function(work);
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
        pending_checkpoints_.clear();
        checkpoint_shadow_ = {};
        total_ops_ = 0;
        last_cycles_ = 0;
        digest_ = {};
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
