#include "device_vp.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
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

std::uint32_t rotl32(std::uint32_t value, unsigned n) {
  n &= 31U;
  return n == 0U ? value : (value << n) | (value >> (32U - n));
}

std::uint32_t sign_extend_imm(std::uint32_t raw17) {
  return (raw17 & 0x10000U) ? (raw17 | 0xfffe0000U) : raw17;
}

unsigned multiplier_bytes(std::uint32_t value) {
  // The documented multiplier is operand dependent.  This implementation
  // matches the observed byte-serial multiplier: it scans low to high while
  // higher bytes still differ from the sign-extension byte.
  const std::uint32_t sign = (value & 0x80000000U) ? 0xffffffffU : 0U;
  unsigned count = 0;
  for (unsigned byte = 0; byte < 4U; ++byte) {
    const std::uint32_t low = (value >> (byte * 8U)) & 0xffU;
    ++count;
    if (low != 0U) {
      bool rest_is_sign = true;
      for (unsigned r = byte + 1U; r < 4U && rest_is_sign; ++r) {
        if (((value >> (r * 8U)) & 0xffU) != ((sign >> (r * 8U)) & 0xffU)) rest_is_sign = false;
      }
      if (rest_is_sign) break;
    }
  }
  return count;
}

struct ParsedEntry {
  std::uint32_t operand = 0;
  std::uint32_t value = 0;
  unsigned tag = 0;
};

struct ParsedRow {
  unsigned mode = 0;
  unsigned dst = 0;
  std::vector<ParsedEntry> entries;
};

struct ParsedStream {
  std::vector<ParsedRow> rows;
};

bool parse_stream(const std::uint8_t* csr, const std::uint32_t* regs,
                  ParsedStream& stream) {
  const std::uint32_t row_base = regs[0U];
  const std::uint32_t num_rows = regs[1U];
  const std::uint32_t ent_base = regs[2U];
  if (row_base > 4096U || num_rows > 4096U - row_base) return false;
  stream.rows.reserve(num_rows);
  for (std::uint32_t r = 0; r < num_rows; ++r) {
    const std::uint32_t row_index = row_base + r;
    const std::uint32_t lo = load_le32(csr + row_index * 8U);
    const std::uint32_t hi = load_le32(csr + row_index * 8U + 4U);
    ParsedRow row;
    row.mode = (lo >> 17U) & 3U;
    row.dst = lo & 0x1ffffU;
    const unsigned nnz = hi & 0xffffU;
    const unsigned ent_off = hi >> 16U;
    if (row.mode > 2U) return false;
    if (row.mode == 1U && nnz == 0U) return false;
    const auto entry_begin = static_cast<std::uint64_t>(ent_base) + ent_off;
    if (entry_begin > 4096U || nnz > 4096U - entry_begin) return false;
    row.entries.reserve(nnz);
    for (unsigned k = 0; k < nnz; ++k) {
      const std::uint32_t index = static_cast<std::uint32_t>(entry_begin) + k;
      const std::uint32_t e_lo = load_le32(csr + index * 8U);
      const std::uint32_t e_hi = load_le32(csr + index * 8U + 4U);
      ParsedEntry entry;
      entry.operand = e_lo & 0x1ffffU;
      entry.value = e_hi;
      entry.tag = (e_lo >> 17U) & 31U;
      row.entries.push_back(entry);
    }
    stream.rows.push_back(std::move(row));
  }
  return true;
}

struct RetireEvent {
  int cycle = 0;
  int stream = 0;
  int row = -1;
  int entry = -1;  // -1 means empty-row retirement
};

unsigned operation_count(const ParsedStream& s) {
  unsigned total = 0;
  for (const auto& row : s.rows) total += row.entries.empty() ? 1U : static_cast<unsigned>(row.entries.size());
  return total;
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
  pending_checkpoints_.clear();
  checkpoint_shadow_ = {};
  total_ops_ = 0;
  digest_ = {};

  ParsedStream streams[2];
  for (unsigned s = 0; s < 2U; ++s) {
    const std::uint8_t* csr = s == 0U ? csr0_.data() : csr1_.data();
    const std::uint32_t* regs = &stream_regs_[s * 3U];
    if (!parse_stream(csr, regs, streams[s])) {
      status_ &= ~1U;
      status_ |= 4U;
      cycles = 0;
      last_cycles_ = cycles;
      return;
    }
  }
  if (streams[0].rows.empty()) {
    status_ &= ~1U;
    status_ |= 4U;
    cycles = 0;
    last_cycles_ = cycles;
    return;
  }

  total_ops_ = operation_count(streams[0]) + operation_count(streams[1]);
  if (total_ops_ < 128U || total_ops_ > 3072U || (total_ops_ & 127U)) {
    status_ &= ~1U;
    status_ |= 4U;
    cycles = 0;
    last_cycles_ = cycles;
    return;
  }

  auto event_latency = [](const ParsedRow& row, const ParsedEntry& e) -> unsigned {
    if (e.value == 0U) return 1U;
    unsigned b = multiplier_bytes(e.value);
    if (row.mode == 1U) return 1U;  // UPD has no iterative multiplier.
    return b == 0U ? 1U : b;
  };

  std::array<std::vector<RetireEvent>, 2> stream_events;
  for (unsigned s = 0; s < 2U; ++s) {
    auto& events = stream_events[s];
    events.reserve(operation_count(streams[s]));
    int next = 0;
    for (int r = 0; r < static_cast<int>(streams[s].rows.size()); ++r) {
      const ParsedRow& row = streams[s].rows[r];
      if (row.entries.empty()) {
        int cur = (next == 0) ? 5 : next + 2;
        events.push_back(RetireEvent{cur, static_cast<int>(s), r, -1});
        next = cur;
        continue;
      }
      int first_lat = static_cast<int>(event_latency(row, row.entries.front()));
      int cur = (next == 0) ? (4 + first_lat) : (next + first_lat + 1);
      for (int k = 0; k < static_cast<int>(row.entries.size()); ++k) {
        events.push_back(RetireEvent{cur, static_cast<int>(s), r, k});
        if (k + 1 < static_cast<int>(row.entries.size())) {
          int lat = static_cast<int>(event_latency(row, row.entries[k + 1U]));
          cur += lat;
        }
      }
      next = cur;
    }
  }

  // Simplified vector-cache/MSHR memory timing model for SPMV reads and UPD
  // read-modify-write operations.  It is intentionally kept near the public
  // structure sizes and uses arrival-order scheduling for cache fills.
  {
    constexpr std::uint32_t kLatency = 25U;
    constexpr std::uint32_t kGap = 8U;
    constexpr std::uint32_t kRowPenalty = 6U;
    constexpr unsigned kMshrs = 4U;
    constexpr unsigned kWays = 4U;
    int ways[32][4];
    unsigned ages[32][4] = {};
    for (auto& set : ways) for (int& line : set) line = -1;
    struct Fill { std::uint32_t line = 0; int complete = 0; };
    std::vector<Fill> fills;
    int bank_ready[4] = {0, 0, 0, 0};
    int open_row[4] = {-1, -1, -1, -1};
    unsigned time_now = 1;
    std::array<std::vector<int>, 2> ready;
    for (unsigned s = 0; s < 2U; ++s) ready[s].assign(stream_events[s].size(), 0);

    struct Req {
      unsigned stream = 0;
      unsigned index = 0;
      int raw = 0;
      std::uint32_t line = 0;
      std::uint32_t word = 0;
      bool memory = false;
    };
    std::vector<Req> reqs;
    reqs.reserve(total_ops_);
    for (unsigned s = 0; s < 2U; ++s) {
      for (unsigned i = 0; i < stream_events[s].size(); ++i) {
        const RetireEvent& ev = stream_events[s][i];
        Req rq{};
        rq.stream = s;
        rq.index = i;
        rq.raw = ev.cycle;
        rq.line = 0xffU;
        if (ev.entry >= 0) {
          const ParsedRow& row = streams[s].rows[ev.row];
          const ParsedEntry& e = row.entries[ev.entry];
          if (e.value != 0U && row.mode != 2U) {
            rq.memory = true;
            rq.line = e.operand >> 2U;
            rq.word = e.operand;
          }
        }
        reqs.push_back(rq);
      }
    }
    std::sort(reqs.begin(), reqs.end(), [](const Req& a, const Req& b) {
      if (a.raw != b.raw) return a.raw < b.raw;
      if (a.stream != b.stream) return a.stream < b.stream;
      return a.index < b.index;
    });

    for (const Req& rq : reqs) {
      const int req = rq.raw;
      time_now = std::max(time_now, static_cast<unsigned>(req));
      int ready_cycle = req;
      if (rq.memory) {
        const std::uint32_t line = rq.line;
        const unsigned set = line & 31U;
        int hit_way = -1;
        for (unsigned w = 0; w < kWays; ++w) {
          if (ways[set][w] == static_cast<int>(line)) { hit_way = static_cast<int>(w); break; }
        }
        bool pending = false;
        int pending_complete = 0;
        for (const Fill& f : fills) {
          if (f.line == line) { pending = true; pending_complete = f.complete; break; }
        }
        if (hit_way >= 0) {
          ready_cycle = req;
          for (unsigned w = 0; w < kWays; ++w) ages[set][w] >>= 1U;
          ages[set][hit_way] |= 0x80000000U;
        } else if (pending) {
          ready_cycle = pending_complete;
        } else {
          int issue = req;
          // Free fills that complete at or before the current issue point.
          for (;;) {
            fills.erase(std::remove_if(fills.begin(), fills.end(),
                [&](const Fill& f) { return f.complete <= issue; }), fills.end());
            if (fills.size() < kMshrs) break;
            int earliest = fills.front().complete;
            for (const Fill& f : fills) earliest = std::min(earliest, f.complete);
            issue = std::max(issue, earliest);
          }
          // Reserve the next memory-service slot.
          const unsigned bank = (rq.word >> 15U) & 3U;
          const unsigned row = (rq.word >> 8U) & 0x7fU;
          int complete = std::max(issue + static_cast<int>(kLatency), bank_ready[bank]);
          if (open_row[bank] >= 0 && open_row[bank] != static_cast<int>(row)) {
            complete = std::max(complete, bank_ready[bank] + static_cast<int>(kRowPenalty));
          }
          bank_ready[bank] = complete + static_cast<int>(kGap);
          open_row[bank] = static_cast<int>(row);
          fills.push_back(Fill{line, complete});
          ready_cycle = complete;

          int alloc_way = -1;
          for (unsigned w = 0; w < kWays; ++w) if (ways[set][w] < 0) { alloc_way = static_cast<int>(w); break; }
          if (alloc_way < 0) {
            unsigned oldest = 0;
            for (unsigned w = 1; w < kWays; ++w) if (ages[set][w] < ages[set][oldest]) oldest = w;
            alloc_way = static_cast<int>(oldest);
          }
          ways[set][alloc_way] = static_cast<int>(line);
          ages[set][alloc_way] = 0xffffffffU;
        }
      }
      ready[rq.stream][rq.index] = ready_cycle;
    }

    for (unsigned s = 0; s < 2U; ++s) {
      int prev_retire = 0;
      int prev_raw = 0;
      for (unsigned i = 0; i < stream_events[s].size(); ++i) {
        int raw = stream_events[s][i].cycle;
        int r = std::max(raw, ready[s][i]);
        if (i > 0U) {
          int stride = std::max(1, raw - prev_raw);
          r = std::max(r, prev_retire + stride);
        }
        stream_events[s][i].cycle = r;
        prev_retire = r;
        prev_raw = raw;
      }
    }
  }

  std::vector<RetireEvent> events;
  events.reserve(total_ops_);
  for (unsigned s = 0; s < 2U; ++s) {
    for (const RetireEvent& ev : stream_events[s]) events.push_back(ev);
  }
  std::sort(events.begin(), events.end(), [](const RetireEvent& a, const RetireEvent& b) {
    if (a.cycle != b.cycle) return a.cycle < b.cycle;
    if (a.stream != b.stream) return a.stream < b.stream;
    if (a.row != b.row) return a.row < b.row;
    return a.entry < b.entry;
  });

  std::array<std::uint32_t, 2> dig = {};
  std::array<std::uint32_t, 2> row_acc = {};
  unsigned retired = 0;
  int previous_checkpoint_cycle = 0;
  int max_cycle = 0;
  bool any_const_drain = false;

  for (const RetireEvent& ev : events) {
    const ParsedRow& row = streams[ev.stream].rows[ev.row];
    if (ev.entry == 0) row_acc[ev.stream] = 0;
    std::uint32_t result = 0;
    if (ev.entry < 0) {
      result = 0;
      if (row.mode != 1U) store_le32(data_.data() + row.dst * 4U, 0U);
    } else {
      const ParsedEntry& e = row.entries[ev.entry];
      const bool final_entry = (ev.entry + 1 == static_cast<int>(row.entries.size()));
      if (row.mode == 1U) {
        if (e.value != 0U) {
          const std::uint32_t addr = e.operand * 4U;
          const std::uint32_t x = load_le32(data_.data() + addr);
          const std::uint32_t next = x + e.value;
          store_le32(data_.data() + addr, next);
          result = next;
        }
      } else {
        std::uint32_t mux = 0;
        if (row.mode == 0U) {
          if (e.value != 0U || final_entry) mux = load_le32(data_.data() + e.operand * 4U);
        } else {
          mux = sign_extend_imm(e.operand);
        }
        if (e.value == 0U && !final_entry) {
          result = 0;
        } else {
          const std::uint32_t product =
              static_cast<std::uint32_t>(static_cast<std::uint64_t>(e.value) * mux);
          row_acc[ev.stream] += product;
          result = final_entry ? row_acc[ev.stream] : product;
          if (final_entry) store_le32(data_.data() + row.dst * 4U, row_acc[ev.stream]);
        }
      }
    }

    dig[ev.stream] = rotl32(dig[ev.stream], 5U) ^ result;
    ++retired;
    if (max_cycle < ev.cycle) max_cycle = ev.cycle;
    if ((retired & 127U) == 0U) {
      bool final_row_event = ev.entry >= 0 &&
          ev.entry + 1 == static_cast<int>(row.entries.size());
      bool const_nonzero_row = row.mode == 2U &&
          std::any_of(row.entries.begin(), row.entries.end(),
                      [](const ParsedEntry& pe) { return pe.value != 0U; });
      int checkpoint_cycle = ev.cycle;
      if (final_row_event && const_nonzero_row) {
        checkpoint_cycle += 1;
        any_const_drain = true;
      }
      Checkpoint cp{};
      cp.delta = static_cast<std::uint32_t>(checkpoint_cycle - previous_checkpoint_cycle);
      cp.digest0 = dig[0];
      cp.digest1 = dig[1];
      pending_checkpoints_.push_back(cp);
      previous_checkpoint_cycle = checkpoint_cycle;
      if (max_cycle < checkpoint_cycle) max_cycle = checkpoint_cycle;
    }
  }

  (void)any_const_drain;
  digest_[0] = dig[0];
  digest_[1] = dig[1];
  status_ &= ~1U;
  status_ |= 2U;
  cycles = std::max(1U, static_cast<std::uint32_t>(max_cycle));
  last_cycles_ = cycles;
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
