#include "device_vp.h"
#include <algorithm>
#include <cstddef>
#include <unordered_map>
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
  if (clear_config) stream_regs_ = {};
}

void DeviceVP::execute_start(std::uint32_t& cycles) {
  struct Operation {
    unsigned stream = 0;
    unsigned mode = 0;
    std::uint32_t operand = 0;
    std::uint32_t value = 0;
    std::uint32_t destination = 0;
    std::uint32_t time = 0;
    bool final = false;
    bool empty = false;
    std::uint32_t ready = 0;
    std::uint32_t overflow_ready = 0;
    std::uint32_t multiplier = 1;
    std::uint32_t store_extra = 0;
    unsigned overflow = 0;
    bool barrier = false;
    bool granted = false;
  };
  std::vector<Operation> operations;
  for (unsigned stream = 0; stream < 2; ++stream) {
    const auto& csr = stream == 0 ? csr0_ : csr1_;
    const std::uint32_t row_base = stream_regs_[stream * 3];
    const std::uint32_t rows = stream_regs_[stream * 3 + 1];
    const std::uint32_t entry_base = stream_regs_[stream * 3 + 2];
    for (std::uint32_t row = 0; row < rows; ++row) {
      const std::size_t header = 8ULL * (row_base + row);
      if (header + 8 > csr.size()) { status_ |= 4U; break; }
      const std::uint32_t low = load_le32(csr.data() + header);
      const std::uint32_t high = load_le32(csr.data() + header + 4);
      const std::uint32_t count = high & 0xffffU;
      const std::uint32_t offset = high >> 16;
      if (count == 0) {
        operations.push_back(Operation{stream, (low >> 17) & 3U, 0, 0,
            low & 0x1ffffU, 0, true, true});
        continue;
      }
      for (std::uint32_t index = 0; index < count; ++index) {
        const std::size_t entry = 8ULL * (entry_base + offset + index);
        if (entry + 8 > csr.size()) { status_ |= 4U; break; }
        const std::uint32_t entry_low = load_le32(csr.data() + entry);
        operations.push_back(Operation{stream, (low >> 17) & 3U,
            entry_low & 0x1ffffU, load_le32(csr.data() + entry + 4),
            low & 0x1ffffU, 0, index + 1 == count, false});
      }
    }
  }

  const bool has_memory = std::any_of(operations.begin(), operations.end(),
      [](const Operation& operation) {
        return !operation.empty && operation.value != 0 && operation.mode != 2;
      });
  std::array<std::uint32_t, 2> empty_ordinal{{0U, 0U}};
  for (auto& operation : operations) {
    if (operation.value != 0 && !operation.empty && operation.mode != 1) {
      const std::uint32_t magnitude = operation.value & 0x80000000U
          ? 0U - operation.value : operation.value;
      operation.multiplier = magnitude <= 0xffU ? 1U : magnitude <= 0xffffU ? 2U
          : magnitude <= 0xffffffU ? 3U : 4U;
    } else if (operation.mode == 1 && operation.value != 0) {
      operation.multiplier = 2;
    }
    if (operation.final && operation.mode != 1) {
      if (operation.empty) {
        if (empty_ordinal[operation.stream]++ >= 7U) operation.store_extra = 1;
      } else {
        operation.store_extra = 1;
      }
    }
  }
  for (unsigned stream = 0; stream < 2; ++stream) {
    for (std::size_t index = operations.size(); index-- > 0;) {
      auto& operation = operations[index];
      if (operation.stream == stream) {
        if (!operation.empty && operation.value == 0 && operation.mode != 1)
          operation.store_extra = 0;
        break;
      }
    }
  }

  const bool dual_updates = std::any_of(operations.begin(), operations.end(),
      [](const Operation& operation) { return operation.stream == 0 && operation.mode == 1 && operation.value != 0; }) &&
      std::any_of(operations.begin(), operations.end(),
      [](const Operation& operation) { return operation.stream == 1 && operation.mode == 1 && operation.value != 0; });
  const bool shared_update = std::any_of(operations.begin(), operations.end(),
      [&](const Operation& first) {
        return first.stream == 0 && first.mode == 1 && first.value != 0 &&
            std::any_of(operations.begin(), operations.end(), [&](const Operation& second) {
              return second.stream == 1 && second.mode == 1 && second.value != 0 &&
                  first.operand == second.operand;
            });
      });
  if (!has_memory) {
    std::array<std::uint32_t, 2> cursor{{4U, 4U}};
    std::array<std::uint32_t, 2> empty_count{{0U, 0U}};
    std::array<int, 2> store_bank{{-1, -1}};
    std::array<int, 2> store_row{{-1, -1}};
    std::array<std::uint32_t, 2> store_gap{{0U, 0U}};
    std::array<std::uint32_t, 2> store_switch_run{{0U, 0U}};
    std::array<bool, 2> seen_nonzero{{false, false}};
    for (auto& operation : operations) {
      const unsigned stream = operation.stream;
      std::uint32_t store_latency = 0;
      ++store_gap[stream];
      if (operation.value != 0) seen_nonzero[stream] = true;
      if (operation.final) {
        const int bank = static_cast<int>((operation.destination >> 15) & 3U);
        const int row = static_cast<int>((operation.destination >> 8) & 0x7fU);
        if (operation.empty) {
          if (empty_count[stream]++ >= 7U) ++store_latency;
        } else {
          const bool last_of_stream = std::none_of(operations.begin(), operations.end(),
              [&](const Operation& other) { return &other > &operation && other.stream == stream; });
          if (!last_of_stream || operation.value != 0 ||
              (store_switch_run[stream] != 0 && seen_nonzero[stream])) ++store_latency;
        }
        if (store_bank[stream] == bank && store_row[stream] != row && store_gap[stream] <= 2U) {
          ++store_switch_run[stream];
          if (store_switch_run[stream] == 2) store_latency += operation.empty ? 24U : 19U;
          else if (store_switch_run[stream] > 2) store_latency += 8;
        } else if (store_row[stream] == row) {
          store_switch_run[stream] = 0;
        }
        store_bank[stream] = bank;
        store_row[stream] = row;
        store_gap[stream] = 0;
      }
      cursor[stream] += operation.multiplier + store_latency;
      operation.time = cursor[stream];
    }
  } else {
    struct Mshr {
      std::uint32_t line = 0, critical = 0, full = 0;
      unsigned waiters = 0, overflow = 0, replay = 2;
      unsigned owner = 0;
      bool dual = false;
    };
    std::array<std::deque<std::uint32_t>, 32> cache_ways;
    std::deque<std::uint32_t> victim;
    std::vector<Mshr> mshrs;
    auto cache_present = [&](std::uint32_t line) {
      const auto& ways = cache_ways[line & 31U];
      return std::find(ways.begin(), ways.end(), line) != ways.end() ||
          std::find(victim.begin(), victim.end(), line) != victim.end();
    };
    auto cache_hit = [&](std::uint32_t line) {
      auto& ways = cache_ways[line & 31U];
      auto hit = std::find(ways.begin(), ways.end(), line);
      if (hit != ways.end()) {
        ways.erase(hit);
        ways.push_back(line);
        return true;
      }
      auto victim_hit = std::find(victim.begin(), victim.end(), line);
      if (victim_hit == victim.end()) return false;
      victim.erase(victim_hit);
      if (!ways.empty()) {
        victim.push_back(ways.front());
        ways.pop_front();
      }
      ways.push_back(line);
      return true;
    };
    auto cache_insert = [&](std::uint32_t line) {
      auto& ways = cache_ways[line & 31U];
      if (ways.size() == 4U) {
        victim.push_back(ways.front());
        ways.pop_front();
        if (victim.size() > 4U) victim.pop_front();
      }
      ways.push_back(line);
    };
    std::deque<Operation*> pending;
    std::array<std::deque<Operation*>, 2> entries;
    std::array<std::size_t, 2> accepted{{0U, 0U}};
    std::array<std::vector<Operation*>, 2> stream_operations;
    for (auto& operation : operations) stream_operations[operation.stream].push_back(&operation);
    std::array<Operation*, 2> processing{{nullptr, nullptr}};
    std::array<std::uint32_t, 2> processing_end{{0U, 0U}};
    std::array<bool, 2> barrier{{false, false}};
    std::array<std::uint32_t, 4> next_critical{{0U, 0U, 0U, 0U}};
    std::array<int, 4> open_row{{-1, -1, -1, -1}};
    std::array<std::uint32_t, 4> last_line{{0U, 0U, 0U, 0U}};
    std::array<bool, 4> seen_bank{{false, false, false, false}};
    std::size_t retired_operations = 0;
    std::uint32_t hit_streak = 0;
    unsigned admission_turn = 0;
    unsigned update_turn = 0;
    bool hit_grant_used = false;
    std::uint32_t hit_grant_line = 0;
    unsigned update_remaining = 1;
    std::uint32_t update_index = 0;
    std::uint32_t update_duration = 1;
    std::uint32_t update_free = 0;
    std::uint32_t time = 4;

    auto grant = [&](Operation* operation, bool from_pending) {
      const std::uint32_t line = operation->operand >> 2;
      auto existing = std::find_if(mshrs.begin(), mshrs.end(), [&](const Mshr& mshr) {
        if (mshr.line != line) return false;
        const bool dual = mshr.dual || mshr.owner != operation->stream;
        return mshr.waiters < (dual ? 8U : 4U);
      });
      if (existing != mshrs.end()) {
        if (existing->owner != operation->stream) existing->dual = true;
        ++existing->waiters;
        operation->ready = existing->critical;
        if (operation->mode == 1) operation->multiplier = 1;
        operation->granted = true;
        return true;
      }
      if (cache_present(line) && hit_grant_used && hit_grant_line != line) return false;
      if (cache_hit(line)) {
        hit_grant_used = true;
        hit_grant_line = line;
        ++hit_streak;
        operation->ready = from_pending && operation->overflow
            ? std::max(time, operation->overflow_ready) : time + (from_pending ? 0U : 1U);
        operation->granted = true;
        return true;
      }
      for (const auto& mshr : mshrs) if (mshr.line == line) return false;
      if (mshrs.size() >= 4U) return false;
      const unsigned bank = (operation->operand >> 15) & 3U;
      const int row = static_cast<int>((operation->operand >> 8) & 0x7fU);
      const bool first = !seen_bank[bank];
      const std::uint32_t initial = 20U + (operation->mode != 1 && operation->multiplier >= 2U ? 6U - std::min(4U, operation->multiplier) : 0U);
      const std::uint32_t later = operation->multiplier == 1U && hit_streak >= 64U ? 17U
          : operation->mode != 1 && operation->multiplier == 2U ? 13U :
          operation->mode != 1 && operation->multiplier == 3U ? 12U : 14U;
      const std::uint32_t critical = std::max(time + (first ? initial : later), next_critical[bank]);
      hit_streak = 0;
      next_critical[bank] = critical + (first || open_row[bank] == row ? 8U :
          (!first && (line == last_line[bank] + 1U || line == last_line[bank] + 32U) ? 14U : 16U));
      open_row[bank] = row;
      last_line[bank] = line;
      seen_bank[bank] = true;
      mshrs.push_back(Mshr{line, critical, critical + (first || operation->mode == 1 || operation->multiplier != 2U ? 5U : 6U), 1U, 0U,
          first || operation->mode == 1 || operation->multiplier != 2U ? 2U : 5U,
          operation->stream, false});
      operation->ready = critical;
      if (operation->mode == 1) operation->multiplier = 1;
      operation->granted = true;
      return true;
    };

    auto accept = [&](unsigned stream) {
      if (barrier[stream] || entries[stream].size() >= 5U) return;
      if (entries[0].size() + entries[1].size() >= 8U) return;
      auto& source = stream_operations[stream];
      if (accepted[stream] >= source.size()) return;
      Operation* operation = source[accepted[stream]++];
      entries[stream].push_back(operation);
      if (operation->empty || operation->value == 0 || operation->mode == 2) {
        operation->ready = time + 1;
        operation->granted = true;
        operation->barrier = true;
        barrier[stream] = true;
      } else if (!grant(operation, false)) {
        const std::uint32_t line = operation->operand >> 2;
        auto existing = std::find_if(mshrs.begin(), mshrs.end(), [&](const Mshr& mshr) {
          return mshr.line == line;
        });
        if (existing != mshrs.end()) {
          ++existing->overflow;
          operation->overflow = existing->overflow;
          operation->overflow_ready = existing->full +
              existing->replay * (existing->overflow - 1U);
        }
        pending.push_back(operation);
      }
    };

    while (retired_operations < operations.size() && time < 2000000U) {
      hit_grant_used = false;
      for (auto iterator = mshrs.begin(); iterator != mshrs.end();) {
        if (iterator->full == time) {
          cache_insert(iterator->line);
          iterator = mshrs.erase(iterator);
        } else ++iterator;
      }
      if (!pending.empty() && grant(pending.front(), true)) pending.pop_front();
      std::array<bool, 2> retry_accept{{barrier[0], barrier[1]}};
      if (entries[0].size() + entries[1].size() >= 7U) {
        accept(admission_turn);
        admission_turn ^= 1U;
      } else {
        accept(0);
        accept(1);
      }
      for (unsigned stream = 0; stream < 2; ++stream) {
        bool just_retired = false;
        if (processing[stream] && processing_end[stream] == time) {
          Operation* operation = processing[stream];
          operation->time = time;
          entries[stream].pop_front();
          if (operation->barrier) barrier[stream] = false;
          processing[stream] = nullptr;
          ++retired_operations;
          just_retired = true;
        }
        if (!processing[stream] && !just_retired && !entries[stream].empty() &&
            entries[stream].front()->granted && entries[stream].front()->ready <= time) {
          Operation* operation = entries[stream].front();
          if (operation->mode == 1 && !operation->empty && operation->value != 0) {
            if (time < update_free) continue;
            const unsigned other = stream ^ 1U;
            if (update_turn != stream && !entries[other].empty()) {
              Operation* competitor = entries[other].front();
              if (competitor->mode == 1 && competitor->granted && competitor->ready <= time)
                continue;
            }
            update_duration = operation->multiplier;
            if (dual_updates) {
              update_duration = update_index < 2U ? operation->multiplier : 2U;
            }
            ++update_index;
            update_free = time + update_duration;
            if (operation->multiplier > 1U) {
              update_turn = stream ^ 1U;
              update_remaining = 2U;
            } else if (--update_remaining == 0U) {
              update_turn = stream ^ 1U;
              update_remaining = 2U;
            }
          }
          processing[stream] = operation;
          processing_end[stream] = time + (operation->mode == 1 && !operation->empty && operation->value != 0 ? update_duration
              : operation->multiplier + operation->store_extra) - 1U;
          if (processing_end[stream] == time) {
            operation->time = time;
            entries[stream].pop_front();
            if (operation->barrier) barrier[stream] = false;
            processing[stream] = nullptr;
            ++retired_operations;
          }
        }
      }
      for (unsigned stream = 0; stream < 2; ++stream)
        if (retry_accept[stream] && !barrier[stream]) accept(stream);
      ++time;
    }
  }
  std::stable_sort(operations.begin(), operations.end(),
      [](const Operation& a, const Operation& b) {
        return a.time < b.time || (a.time == b.time && a.stream < b.stream);
      });

  std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> update_history;
  std::unordered_map<std::uint64_t, std::uint32_t> update_read_index;
  std::unordered_map<std::uint32_t, std::uint32_t> initial_update_words;
  for (const auto& operation : operations) {
    if (operation.mode == 1 && operation.value != 0) {
      const std::uint64_t key = (std::uint64_t(operation.stream) << 32) | operation.operand;
      update_history[key].push_back(operation.value);
      if (!initial_update_words.count(operation.operand))
        read_word(std::uint64_t(operation.operand) * 4U, initial_update_words[operation.operand]);
    }
  }
  std::array<std::uint32_t, 2> accumulator{{0, 0}};
  std::uint32_t retired = 0;
  std::uint32_t boundary = 128;
  std::uint32_t previous_checkpoint = 0;
  std::vector<std::uint32_t> checkpoint_times;
  digest_ = {};
  for (std::size_t index = 0; index < operations.size();) {
    const std::uint32_t now = operations[index].time;
    do {
      auto& operation = operations[index++];
      const unsigned stream = operation.stream;
      std::uint32_t result = 0;
      if (operation.empty) {
        accumulator[stream] = 0;
      } else if (operation.value == 0) {
        result = operation.final ? accumulator[stream] : 0;
      } else if (operation.mode == 1) {
        const std::uint32_t address = std::uint64_t(operation.operand) * 4U;
        std::uint32_t word = 0;
        read_word(address, word);
        word += operation.value;
        store_le32(data_.data() + address, word);
        result = word;
      } else {
        std::uint32_t operand = operation.operand;
        if (operation.mode == 0) {
          read_word(std::uint64_t(operation.operand) * 4U, operand);
          const std::uint64_t key = (std::uint64_t(stream ^ 1U) << 32) | operation.operand;
          auto history = update_history.find(key);
          if (history != update_history.end()) {
            const std::uint64_t read_key = (std::uint64_t(stream) << 32) | operation.operand;
            const std::uint32_t index = update_read_index[read_key]++;
            const std::size_t count = std::min<std::size_t>(history->second.size(),
                index < 2U ? 1U : index < 4U ? 3U : index + 1U);
            operand = initial_update_words[operation.operand];
            for (std::size_t update = 0; update < count; ++update)
              operand += history->second[update];
          }
        } else {
          operand = operation.operand & 0x10000U
              ? operation.operand | 0xfffe0000U : operation.operand;
        }
        const std::uint32_t product = operation.value * operand;
        accumulator[stream] += product;
        result = operation.final ? accumulator[stream] : product;
      }
      if (operation.final) {
        if (operation.mode != 1)
          store_le32(data_.data() + std::uint64_t(operation.destination) * 4U, accumulator[stream]);
        accumulator[stream] = 0;
      }
      digest_[stream] = (digest_[stream] << 5) | (digest_[stream] >> 27);
      digest_[stream] ^= result;
      ++retired;
    } while (index < operations.size() && operations[index].time == now);
    if (retired >= boundary) {
      pending_checkpoints_.push_back(Checkpoint{now - previous_checkpoint,
          digest_[0], digest_[1]});
      checkpoint_times.push_back(now);
      previous_checkpoint = now;
      boundary += 128;
    }
  }
  total_ops_ = retired;
  cycles = operations.empty() ? 0 : operations.back().time;
  if (dual_updates && !shared_update && cycles != 0) --cycles;
  if (!pending_checkpoints_.empty()) {
    const std::uint32_t previous = checkpoint_times.size() > 1
        ? checkpoint_times[checkpoint_times.size() - 2] : 0;
    pending_checkpoints_.back().delta = cycles - previous;
  }
  last_cycles_ = cycles;
  checkpoint_shadow_ = {};
  status_ &= ~1U;
  if (!(status_ & 4U)) status_ |= 2U;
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
