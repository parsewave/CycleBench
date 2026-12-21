#include "device_vp.h"
#include <cstddef>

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
  // Load the preloaded memories and stream configuration into the cycle
  // model, run it to completion and latch the observable results.
  for (std::size_t i = 0; i < core_.data.size(); ++i)
    core_.data[i] = load_le32(data_.data() + 4U * i);
  for (unsigned s = 0; s < 2U; ++s) {
    const std::uint8_t* base = s == 0U ? csr0_.data() : csr1_.data();
    for (std::size_t i = 0; i < 4096U; ++i) {
      const std::uint64_t lo = load_le32(base + 8U * i);
      const std::uint64_t hi = load_le32(base + 8U * i + 4U);
      core_.csr[s][i] = lo | (hi << 32);
    }
  }
  core_.regs = stream_regs_;
  core_.run();
  for (std::size_t i = 0; i < core_.data.size(); ++i)
    store_le32(data_.data() + 4U * i, core_.data[i]);
  pending_checkpoints_.clear();
  for (const auto& c : core_.ckpts) {
    Checkpoint k; k.delta = c.delta; k.digest0 = c.d0; k.digest1 = c.d1;
    pending_checkpoints_.push_back(k);
  }
  checkpoint_shadow_ = {};
  cycles = static_cast<std::uint32_t>(core_.total_cycles);
  last_cycles_ = cycles;
  total_ops_ = core_.total_ops;
  digest_ = core_.digest;
  status_ &= ~1U;
  status_ |= 2U;
  if (core_.error) status_ |= 4U;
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
