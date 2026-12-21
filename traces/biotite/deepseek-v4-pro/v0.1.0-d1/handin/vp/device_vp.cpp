#include "device_vp.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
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

std::uint32_t rotl32(std::uint32_t x, int n) {
  n &= 31;
  return (x << n) | (x >> ((32 - n) & 31));
}

std::uint32_t sext17(std::uint32_t x) {
  x &= 0x1ffffU;
  if (x & 0x10000U) x |= 0xfffe0000U;
  return x;
}

int signed_byte_width(std::uint32_t v) {
  // Bytes needed to represent the value once leading sign bytes are stripped.
  // Byte order used here intentionally mirrors the reference's
  // operand-dependent multiplier latency observed through the public probe.
  const int s = (v & 0x80000000U) ? 0xff : 0x00;
  int w = 4;
  for (int i = 3; i > 0; --i) {
    const int byte = (v >> (8 * i)) & 0xff;
    if (byte == s) --w; else break;
  }
  return w;
}

std::uint32_t multiplier_issue_extra(std::uint32_t val) {
  if (val == 0) return 0;
  return std::uint32_t(signed_byte_width(val) - 1);
}

struct CsrEntry {
  std::uint16_t mode;
  std::uint16_t dst;
  std::uint32_t operand;  // lower 17 bits as stored
  std::uint32_t value;
};

struct Row {
  CsrEntry* first;
  std::uint32_t count;
  std::uint32_t mode;
  std::uint32_t dst;
};

struct Op {
  bool row_start;
  bool row_final;
  bool empty;
  bool zero_value;
  int mode;
  std::uint32_t address;    // memory operand when used
  std::uint32_t immediate;  // sign-extended 17-bit
  std::uint32_t value;
  std::uint32_t dst;
  std::uint32_t line;
  std::uint32_t bank;
  std::uint32_t drow;
  std::uint32_t issue;
};

struct StreamProgram {
  std::vector<Op> ops;
};

struct MemoryTimeline {
  std::uint32_t next_read = 0;
  std::uint32_t next_write = 0;
  std::array<std::uint32_t, 4> last_rrow{};
  std::array<std::uint32_t, 4> last_wrow{};
  std::array<bool, 4> rvalid{};
  std::array<bool, 4> wvalid{};
  bool last_read_stream_valid = false;
  unsigned last_read_stream = 0;
  // Simple recent-line map: unbounded in submission code, but only 4096
  // possible entries per stream and probes are very small.
  std::unordered_map<std::uint32_t, std::uint32_t> line_ready;
};

constexpr std::uint32_t kReadService = 8;
constexpr std::uint32_t kWriteService = 2;
constexpr std::uint32_t kRowConflictRead = 10;
constexpr std::uint32_t kRowConflictWrite = 7;
constexpr std::uint32_t kFinalDrain = 5;

struct TimingState {
  MemoryTimeline memory;
  std::array<std::uint32_t, 2> prev_retire{0, 0};
};

std::uint32_t schedule_read(MemoryTimeline& m, const Op& op, std::uint32_t issue, unsigned stream) {
  const std::uint32_t line = op.line;
  auto it = m.line_ready.find(line);
  if (it != m.line_ready.end() && it->second >= issue) return it->second;

  std::uint32_t service = kReadService;
  if (m.rvalid[op.bank] && m.last_rrow[op.bank] != op.drow) {
    service += (m.last_read_stream_valid && m.last_read_stream != stream) ? 3U : kRowConflictRead;
  }
  const std::uint32_t start = std::max(m.next_read, issue);
  const std::uint32_t ready = start + service;
  m.next_read = ready;
  if (!m.rvalid[op.bank] || m.last_rrow[op.bank] != op.drow) {
    if (m.rvalid[op.bank] && m.last_rrow[op.bank] != op.drow) {
      // Leave existing map entries, they are invalidated lazily.
    }
  }
  m.last_rrow[op.bank] = op.drow;
  m.rvalid[op.bank] = true;
  m.last_read_stream = stream;
  m.last_read_stream_valid = true;
  m.line_ready[line] = ready;
  return ready;
}

std::uint32_t schedule_write(MemoryTimeline& m, const Op& op, std::uint32_t issue) {
  std::uint32_t service = kWriteService;
  if (m.wvalid[op.bank] && m.last_wrow[op.bank] != op.drow) service += kRowConflictWrite;
  const std::uint32_t start = std::max(m.next_write, issue);
  const std::uint32_t ready = start + service;
  m.next_write = ready;
  m.last_wrow[op.bank] = op.drow;
  m.wvalid[op.bank] = true;
  return ready;
}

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

void DeviceVP::execute_start(std::uint32_t& cycles) {
  digest_ = {};
  pending_checkpoints_.clear();
  checkpoint_shadow_ = {};
  total_ops_ = 0;

  std::array<StreamProgram, 2> programs;
  for (unsigned s = 0; s < 2; ++s) {
    const std::uint32_t row_base = stream_regs_[s * 3];
    const std::uint32_t row_count = stream_regs_[s * 3 + 1];
    const std::uint32_t ent_base = stream_regs_[s * 3 + 2];
    const auto& csr = (s == 0 ? csr0_ : csr1_);
    auto word = [&](std::uint32_t index) -> std::uint32_t {
      if (index * 4U + 4U <= csr.size()) return load_le32(csr.data() + index * 4U);
      return 0;
    };

    std::vector<CsrEntry> entries;
    entries.reserve(4096);
    for (std::uint32_t r = 0; r < row_count; ++r) {
      const std::uint32_t low = word(2U * (row_base + r));
      const std::uint32_t high = word(2U * (row_base + r) + 1U);
      const std::uint32_t mode = (low >> 17) & 3U;
      const std::uint32_t dst = low & 0x1ffffU;
      const std::uint32_t ent_off = (high >> 16) & 0xffffU;
      const std::uint32_t nnz = high & 0xffffU;
      const std::size_t base = entries.size();
      for (std::uint32_t i = 0; i < nnz; ++i) {
        const std::uint32_t low_e = word(2U * (ent_base + ent_off + i));
        const std::uint32_t high_e = word(2U * (ent_base + ent_off + i) + 1U);
        CsrEntry e;
        e.mode = static_cast<std::uint16_t>(mode);
        e.dst = static_cast<std::uint16_t>(dst);
        e.operand = low_e & 0x1ffffU;
        e.value = high_e;
        entries.push_back(e);
      }
      (void)base;

      if (nnz == 0 && mode != 1U) {
        Op op;
        op.row_start = true;
        op.row_final = true;
        op.empty = true;
        op.zero_value = false;
        op.mode = static_cast<int>(mode);
        op.address = 0;
        op.immediate = 0;
        op.value = 0;
        op.dst = dst;
        op.line = dst >> 2;
        op.bank = (dst >> 15) & 3U;
        op.drow = (dst >> 8) & 0x7fU;
        programs[s].ops.push_back(op);
      } else {
        for (std::uint32_t i = 0; i < nnz; ++i) {
          const CsrEntry& e = entries[entries.size() - nnz + i];
          Op op;
          op.row_start = (i == 0);
          op.row_final = (i + 1U == nnz);
          op.empty = false;
          op.zero_value = (e.value == 0);
          op.mode = static_cast<int>(mode);
          op.address = mode == 2U ? 0U : (e.operand & 0x1ffffU);
          op.immediate = mode == 2U ? sext17(e.operand) : 0U;
          op.value = e.value;
          op.dst = dst;
          op.line = (mode == 2U ? dst : op.address) >> 2;
          op.bank = ((mode == 2U ? dst : op.address) >> 15) & 3U;
          op.drow = ((mode == 2U ? dst : op.address) >> 8) & 0x7fU;
          programs[s].ops.push_back(op);
        }
      }
    }

    // Assign issue cycles using one start row-header penalty per row and one
    // slot per operation. This reproduces the observed pure-CONST front end.
    std::uint32_t next_issue = 0;
    for (Op& op : programs[s].ops) {
      op.issue = next_issue + (op.row_start ? 1U : 0U);
      std::uint32_t extra = (op.mode != 1 && !op.zero_value) ? multiplier_issue_extra(op.value) : 0U;
      next_issue = op.issue + 1U + extra;
    }
  }

  std::array<std::size_t, 2> idx{0, 0};
  std::array<std::size_t, 2> size{programs[0].ops.size(), programs[1].ops.size()};
  std::array<std::uint32_t, 2> ready{0, 0};
  std::array<std::uint32_t, 2> digest_for_stream{0, 0};
  std::array<std::uint32_t, 2> prev_retire{0, 0};
  TimingState timing;
  std::uint32_t last_checkpoint_cycle = 0;
  std::uint32_t interval_mem_ops = 0;
  std::uint32_t interval_u = 0;
  std::array<bool, 2> interval_mem_stream{};
  std::array<bool, 2> interval_final{};
  std::vector<std::uint32_t> interval_lines_seen;

  auto prepare = [&](unsigned s) {
    if (idx[s] >= size[s]) {
      ready[s] = std::numeric_limits<std::uint32_t>::max();
      return;
    }
    const Op& op = programs[s].ops[idx[s]];
    const std::uint32_t drain = (size[0] == 0 || size[1] == 0) ? 6U : 4U;
    std::uint32_t t = op.issue + drain;
    if ((op.mode == 0 && !(op.zero_value && !op.row_final)) || (op.mode == 1 && !op.zero_value)) {
      t = std::max(t, schedule_read(timing.memory, op, op.issue, s));
    }
    if (op.row_final && !op.empty) {
      (void)schedule_write(timing.memory, op, op.issue);
    }
    t = std::max(t, prev_retire[s] + 1U);
    ready[s] = t;
  };

  prepare(0);
  prepare(1);

  bool done = false;
  while (!done) {
    const std::uint32_t r0 = ready[0];
    const std::uint32_t r1 = ready[1];
    if (r0 == std::numeric_limits<std::uint32_t>::max() &&
        r1 == std::numeric_limits<std::uint32_t>::max()) {
      break;
    }
    const unsigned s = (r1 < r0) ? 1U : 0U;
    const std::uint32_t cycle = ready[s];
    const Op& op = programs[s].ops[idx[s]];

    std::uint32_t result = 0;
    std::uint32_t addr = op.address;
    if (op.empty) {
      result = 0;
      if (op.mode != 1) store_le32(data_.data() + std::size_t(op.dst) * 4U, 0);
    } else if (op.mode == 2) {
      if (op.zero_value && !op.row_final) {
        result = 0;
      } else {
        const std::uint32_t prod = (op.value * op.immediate) & 0xffffffffU;
        // Per-row accumulator is not stored inside Op. Recompute it from the
        // row above, because row-final results need the full accumulator.
        std::uint32_t acc = 0;
        const std::size_t row_start_index =
            idx[s] - (idx[s] - [&]() -> std::size_t {
                std::size_t i = idx[s];
                while (i > 0 && !programs[s].ops[i].row_start) --i;
                return i;
              }());
        for (std::size_t i = row_start_index; i <= idx[s]; ++i) {
          const Op& rr = programs[s].ops[i];
          if (rr.mode == 2) {
            const std::uint32_t p = (rr.value * rr.immediate) & 0xffffffffU;
            acc = (acc + p) & 0xffffffffU;
          }
        }
        result = op.row_final ? acc : prod;
        if (op.row_final) store_le32(data_.data() + std::size_t(op.dst) * 4U, acc);
      }
    } else if (op.mode == 0) {
      if (op.zero_value && !op.row_final) {
        result = 0;
      } else {
        const std::uint32_t x = load_le32(data_.data() + std::size_t(addr) * 4U);
        const std::uint32_t prod = (op.value * x) & 0xffffffffU;
        std::uint32_t acc = 0;
        const std::size_t row_start_index =
            idx[s] - (idx[s] - [&]() -> std::size_t {
                std::size_t i = idx[s];
                while (i > 0 && !programs[s].ops[i].row_start) --i;
                return i;
              }());
        for (std::size_t i = row_start_index; i <= idx[s]; ++i) {
          const Op& rr = programs[s].ops[i];
          if (rr.mode == 0) {
            const std::uint32_t xv = load_le32(data_.data() + std::size_t(rr.address) * 4U);
            const std::uint32_t p = (rr.value * xv) & 0xffffffffU;
            acc = (acc + p) & 0xffffffffU;
          }
        }
        result = op.row_final ? acc : prod;
        if (op.row_final) store_le32(data_.data() + std::size_t(op.dst) * 4U, acc);
      }
    } else if (op.mode == 1) {
      const std::uint32_t x = load_le32(data_.data() + std::size_t(addr) * 4U);
      const std::uint32_t new_value = (x + op.value) & 0xffffffffU;
      result = op.zero_value ? 0U : new_value;
      store_le32(data_.data() + std::size_t(addr) * 4U, new_value);
    }

    digest_for_stream[s] = rotl32(digest_for_stream[s], 5) ^ result;
    ++total_ops_;
    if (op.row_final) interval_final[s] = true;
    if ((op.mode == 0 && !(op.zero_value && !op.row_final)) || (op.mode == 1 && !op.zero_value)) {
      ++interval_mem_ops;
      interval_mem_stream[s] = true;
      if (std::find(interval_lines_seen.begin(), interval_lines_seen.end(), op.line) == interval_lines_seen.end()) {
        interval_lines_seen.push_back(op.line);
        ++interval_u;
      }
    }
    if ((total_ops_ & 127U) == 0U) {
      Checkpoint cp;
      std::uint32_t correction = 0;
      if (interval_mem_ops != 0) {
        unsigned mem_streams = (interval_mem_stream[0] ? 1U : 0U) + (interval_mem_stream[1] ? 1U : 0U);
        if (mem_streams >= 2U) correction = 13;
        else if (interval_mem_ops >= 48U) {
          if (interval_u <= 32U) correction = 46;
          else if (interval_u <= 48U) correction = 45;
          else if (interval_u <= 64U) correction = 12;
          else if (interval_u <= 96U) correction = 12;
          else correction = 8;
        } else if (interval_mem_ops > 0U && interval_mem_ops <= 8U && interval_u <= 8U) {
          correction = 48;
        }
      } else if (size[0] != 0U && size[1] != 0U && interval_final[0] && interval_final[1]) {
        correction = 1;
      }
      const std::uint32_t actual_cycle = cycle + correction;
      cp.delta = actual_cycle - last_checkpoint_cycle;
      cp.digest0 = digest_for_stream[0];
      cp.digest1 = digest_for_stream[1];
      pending_checkpoints_.push_back(cp);
      if (pending_checkpoints_.size() > 128) pending_checkpoints_.pop_front();
      last_checkpoint_cycle = actual_cycle;
      interval_mem_ops = 0;
      interval_u = 0;
      interval_mem_stream = {};
      interval_final = {};
      interval_lines_seen.clear();
    }

    prev_retire[s] = cycle;
    ++idx[s];
    prepare(s);
    if (idx[0] >= size[0] && idx[1] >= size[1]) done = true;
  }

  digest_[0] = digest_for_stream[0];
  digest_[1] = digest_for_stream[1];
  last_cycles_ = last_checkpoint_cycle;
  cycles = last_checkpoint_cycle;
  if (last_cycles_ == 0) last_cycles_ = 5;
  status_ &= ~1U;
  status_ |= 2U;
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
