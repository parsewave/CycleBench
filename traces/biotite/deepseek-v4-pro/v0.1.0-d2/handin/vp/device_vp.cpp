#include "device_vp.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
constexpr std::uint64_t kOperatorStart = 4;
constexpr std::uint64_t kOperatorBase = 1;
constexpr std::uint64_t kMissBase = 24;
constexpr std::uint64_t kMissExtra = 5;
constexpr std::uint64_t kFinalDrain = 1;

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

std::uint32_t rotl32(std::uint32_t x) {
  return (x << 5) | (x >> 27);
}

std::uint32_t sign_extend_17(std::uint32_t x) {
  return (x & 0x00010000U) ? (x | 0xfffe0000U) : x;
}

unsigned highest_byte(std::uint32_t value) {
  if (value == 0U) return 0;
  unsigned byte = 0;
  while (value >= 0x100U) {
    value >>= 8;
    ++byte;
  }
  return byte;
}

struct SimEntry {
  unsigned mode = 0;
  std::uint32_t operand = 0;
  std::uint32_t value = 0;
  unsigned tag = 0;
};

struct SimRow {
  unsigned mode = 0;
  std::uint32_t dst = 0;
  std::vector<SimEntry> entries;
};

struct SimStream {
  std::vector<SimRow> rows;
  std::vector<unsigned> op_row;
  std::vector<unsigned> op_index;
  std::vector<std::uint64_t> retire;
  unsigned total_ops = 0;
};

struct TimingOp {
  unsigned stream = 0;
  unsigned op = 0;
  std::uint64_t time = 0;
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
  auto read_csr = [this](unsigned stream, unsigned word_index) -> std::uint32_t {
    const auto& mem = (stream == 0U) ? csr0_ : csr1_;
    return load_le32(mem.data() + 4U * word_index);
  };

  SimStream streams[2];
  unsigned total_empty = 0U;
  for (unsigned stream = 0; stream < 2U; ++stream) {
    const unsigned reg = (stream == 0U) ? 0U : 3U;
    const std::uint32_t row_base = stream_regs_[reg];
    const std::uint32_t num_rows = stream_regs_[reg + 1U];
    const std::uint32_t ent_base = stream_regs_[reg + 2U];

    SimStream& sim = streams[stream];
    std::uint64_t core = kOperatorStart;
    unsigned empty_count = 0U;
    for (std::uint32_t r = 0; r < num_rows; ++r) {
      const std::uint32_t low = read_csr(stream, 2U * (row_base + r));
      const std::uint32_t high = read_csr(stream, 2U * (row_base + r) + 1U);
      SimRow row;
      row.mode = (low >> 17) & 3U;
      row.dst = low & 0x1ffffU;
      const unsigned nnz = high & 0xffffU;
      const unsigned entry_off = high >> 16;
      const unsigned entry_begin = 2U * (ent_base + entry_off);

      for (unsigned k = 0; k < nnz; ++k) {
        const std::uint32_t elow = read_csr(stream, entry_begin + 2U * k);
        const std::uint32_t ehigh = read_csr(stream, entry_begin + 2U * k + 1U);
        SimEntry e;
        e.mode = row.mode;
        e.operand = elow & 0x1ffffU;
        e.value = ehigh;
        e.tag = (elow >> 17) & 31U;
        row.entries.push_back(e);

        core += kOperatorBase;
        if (e.value != 0U && row.mode != 1U) {
          core += highest_byte(e.value);
        }
        sim.retire.push_back(core);
        sim.op_row.push_back(sim.rows.size());
        sim.op_index.push_back(k);
        ++sim.total_ops;
      }

      if (nnz == 0U) {
        core += kOperatorBase + 1U;
        ++empty_count;
        ++total_empty;
        sim.retire.push_back(core);
        sim.op_row.push_back(sim.rows.size());
        sim.op_index.push_back(0U);
        ++sim.total_ops;
      }
      sim.rows.push_back(std::move(row));
    }
    if (empty_count != 0U) {
      const unsigned discount = std::min<unsigned>(empty_count, 8U);
      for (std::uint64_t& t : sim.retire) {
        t = (t > discount) ? (t - discount) : 1U;
      }
    }
  }

  std::array<std::uint32_t, 2> digest = {};
  std::array<std::uint32_t, 2> acc = {};
  std::array<int, 2> current_row = {{-1, -1}};

  std::vector<TimingOp> order;
  unsigned pos0 = 0;
  unsigned pos1 = 0;
  while (pos0 < streams[0].retire.size() || pos1 < streams[1].retire.size()) {
    const bool have0 = pos0 < streams[0].retire.size();
    const bool have1 = pos1 < streams[1].retire.size();
    const std::uint64_t t0 = have0 ? streams[0].retire[pos0] : ~0ULL;
    const std::uint64_t t1 = have1 ? streams[1].retire[pos1] : ~0ULL;
    if (t0 < t1 || (t0 == t1 && pos0 <= pos1)) {
      order.push_back({0U, pos0, t0});
      ++pos0;
    } else {
      order.push_back({1U, pos1, t1});
      ++pos1;
    }
  }

  std::vector<std::array<std::uint32_t, 2>> boundary_digests;
  for (std::size_t oi = 0; oi < order.size(); ++oi) {
    const TimingOp& top = order[oi];
    const unsigned s = top.stream;
    const unsigned row = streams[s].op_row[top.op];
    const unsigned kindex = streams[s].op_index[top.op];
    if (current_row[s] != static_cast<int>(row)) {
      current_row[s] = static_cast<int>(row);
      acc[s] = 0;
    }

    const SimRow& srow = streams[s].rows[row];
    const unsigned nnz = static_cast<unsigned>(srow.entries.size());
    if (nnz == 0U) {
      digest[s] = rotl32(digest[s]) ^ 0U;
      store_le32(data_.data() + 4U * (srow.dst & 0x1ffffU), 0U);
    } else {
      const SimEntry& e = srow.entries[kindex];
      const bool final = (kindex + 1U) == nnz;
      std::uint32_t result = 0;
      if (srow.mode == 1U) {
        if (e.value != 0U) {
          const std::uint32_t addr = e.operand & 0x1ffffU;
          const std::uint32_t word =
              load_le32(data_.data() + 4U * addr) + e.value;
          store_le32(data_.data() + 4U * addr, word);
          result = word;
        }
      } else {
        const bool need_read = (e.value != 0U);
        std::uint32_t x = 0;
        if (srow.mode == 2U) {
          x = sign_extend_17(e.operand);
        } else if (need_read) {
          x = load_le32(data_.data() + 4U * (e.operand & 0x1ffffU));
        }
        const std::uint32_t product =
            ((srow.mode == 0U && need_read) || srow.mode == 2U)
                ? (x * e.value)
                : 0U;
        if (final) {
          acc[s] += product;
          result = acc[s];
          store_le32(data_.data() + 4U * (srow.dst & 0x1ffffU), result);
        } else {
          acc[s] += product;
          result = product;
        }
      }
      digest[s] = rotl32(digest[s]) ^ result;
    }

    if ((oi + 1U) % 128U == 0U) {
      boundary_digests.push_back(digest);
    }
  }

  std::vector<std::uint64_t> boundary_times;
  std::vector<bool> seen_line(0x8000U, false);
  std::vector<bool> seen_line_upd(0x8000U, false);
  std::uint64_t cumulative_memory_extra = 0;
  int last_mem_bank = -1;
  int last_mem_row = -1;

  for (std::size_t start = 0; start + 128U <= order.size(); start += 128U) {
    const std::uint64_t boundary = order[start + 127U].time;
    unsigned first_lines = 0;
    unsigned mem_ops = 0;
    unsigned first_lines_upd = 0;
    unsigned mem_ops_upd = 0;
    unsigned row_penalty = 0;
    for (std::size_t i = start; i < start + 128U; ++i) {
      const TimingOp& top = order[i];
      const unsigned s = top.stream;
      const unsigned op = top.op;
      const unsigned row = streams[s].op_row[op];
      const unsigned kindex = streams[s].op_index[op];
      const SimRow& srow = streams[s].rows[row];
      if (kindex >= srow.entries.size()) continue;
      const SimEntry& e = srow.entries[kindex];
      const bool needs_memory =
          (srow.mode == 1U && e.value != 0U) ||
          (srow.mode == 0U && e.value != 0U);
      if (!needs_memory) continue;
      if (srow.mode == 1U) {
        ++mem_ops_upd;
        const std::uint64_t line = e.operand >> 2;
        if (line < seen_line_upd.size() && !seen_line_upd[line]) {
          seen_line_upd[line] = true;
          ++first_lines_upd;
          const int bank = static_cast<int>(line >> 13);
          const int row = static_cast<int>((line >> 6) & 0x7fU);
          if (last_mem_bank >= 0 && bank == last_mem_bank &&
              row != last_mem_row) {
            row_penalty += 5U;
          }
          last_mem_bank = bank;
          last_mem_row = row;
        }
        continue;
      }
      ++mem_ops;
      const std::uint64_t line = e.operand >> 2;
      if (line < seen_line.size() && !seen_line[line]) {
        seen_line[line] = true;
        ++first_lines;
        const int bank = static_cast<int>(line >> 13);
        const int row = static_cast<int>((line >> 6) & 0x7fU);
        if (last_mem_bank >= 0 && bank == last_mem_bank &&
            row != last_mem_row) {
          row_penalty += 5U;
        }
        last_mem_bank = bank;
        last_mem_row = row;
      }
    }

    std::uint64_t mem_extra = 0;
    if (first_lines != 0U) {
      mem_extra = kMissBase;
      if (first_lines > 2U) {
        const std::uint64_t base = kMissExtra * (first_lines - 2U);
        const unsigned avg_words =
            (mem_ops <= first_lines) ? 1U : (mem_ops / first_lines);
        mem_extra += base;
        if (avg_words < 4U) {
          const unsigned gap = (4U - avg_words) * 100U;
          mem_extra += (base * gap + 400U) / 800U;
        }
      }
    }
    if (boundary < 132U && (first_lines != 0U || first_lines_upd != 0U)) {
      mem_extra += (132U - boundary) / 2U;
    }
    if (first_lines_upd != 0U) {
      std::uint64_t upd_extra = kMissBase;
      if (first_lines_upd > 2U) {
        const std::uint64_t base = kMissExtra * (first_lines_upd - 2U);
        const unsigned avg_words =
            (mem_ops_upd <= first_lines_upd)
                ? 1U
                : (mem_ops_upd / first_lines_upd);
        upd_extra += base;
        if (avg_words < 4U) {
          const unsigned gap = (4U - avg_words) * 100U;
          upd_extra += (base * gap + 400U) / 800U;
        }
      }
      (void)row_penalty;
      const unsigned upd_correction = (first_lines_upd <= 2U) ? 4U : 0U;
      const std::uint64_t same_line_traffic =
          (mem_ops_upd > 3U * first_lines_upd + upd_correction)
              ? (mem_ops_upd - 3U * first_lines_upd - upd_correction)
              : 0U;
      mem_extra += upd_extra + same_line_traffic;
    }
    mem_extra += row_penalty;
    cumulative_memory_extra += mem_extra;
    boundary_times.push_back(boundary + cumulative_memory_extra);
  }

  total_ops_ = streams[0].total_ops + streams[1].total_ops;
  digest_[0] = digest[0];
  digest_[1] = digest[1];
  pending_checkpoints_.clear();
  checkpoint_shadow_ = {};

  std::uint64_t previous = 0;
  for (std::size_t i = 0; i < boundary_times.size(); ++i) {
    Checkpoint cp;
    cp.delta = static_cast<std::uint32_t>(boundary_times[i] - previous);
    cp.digest0 = boundary_digests[i][0];
    cp.digest1 = boundary_digests[i][1];
    previous = boundary_times[i];
    pending_checkpoints_.push_back(cp);
  }
  if (!order.empty()) {
    const TimingOp& last = order.back();
    const unsigned ls = last.stream;
    const unsigned lrow = streams[ls].op_row[last.op];
    const unsigned lk = streams[ls].op_index[last.op];
    const SimRow& lr = streams[ls].rows[lrow];
    if (lk < lr.entries.size() && lr.entries[lk].value != 0U) {
      if (!pending_checkpoints_.empty()) {
        pending_checkpoints_.back().delta += kFinalDrain;
        previous += kFinalDrain;
      }
    }
    if (total_empty != 0U && !pending_checkpoints_.empty()) {
      pending_checkpoints_.back().delta += 1U;
      previous += 1U;
    }
  }

  last_cycles_ = static_cast<std::uint32_t>(previous);
  status_ &= ~1U;
  status_ |= 2U;
  cycles = last_cycles_;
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
      if (pending_checkpoints_.empty()) {
        value = 0;
      } else {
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
        std::uint32_t total_cycles = 0;
        execute_start(total_cycles);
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
      trans.get_streaming_width() != 4U ||
      trans.get_byte_enable_ptr() != nullptr) {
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

  if (ok && trans.is_write() && address == kMmioBase &&
      (load_le32(bytes) & 1U)) {
    delay += sc_core::sc_time(10.0 * double(last_cycles_), sc_core::SC_NS);
  }
}
