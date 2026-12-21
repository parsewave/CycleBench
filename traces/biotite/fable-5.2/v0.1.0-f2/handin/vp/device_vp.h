#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

#include "core.h"

// Solver-owned target interface. The implementation is deliberately a
// transport and storage skeleton. Scheduling, retirement, and timing policy
// belong in the submitted model.
class DeviceVP final : public sc_core::sc_module {
 public:
  tlm_utils::simple_target_socket<DeviceVP> sock;
  explicit DeviceVP(sc_core::sc_module_name name);
  void b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay);

 private:
  struct Checkpoint { std::uint32_t delta = 0, digest0 = 0, digest1 = 0; };
  static constexpr std::uint64_t kDataEnd = 0x00080000ULL;
  static constexpr std::uint64_t kCsr0Base = 0x00080000ULL;
  static constexpr std::uint64_t kCsr1Base = 0x00088000ULL;
  static constexpr std::uint64_t kMmioBase = 0x00100000ULL;
  static constexpr std::uint64_t kMmioEnd = 0x00100040ULL;

  std::array<std::uint8_t, 0x80000> data_{};
  std::array<std::uint8_t, 0x8000> csr0_{};
  std::array<std::uint8_t, 0x8000> csr1_{};
  std::array<std::uint32_t, 6> stream_regs_{};
  std::array<std::uint32_t, 2> digest_{};
  std::deque<Checkpoint> pending_checkpoints_;
  Checkpoint checkpoint_shadow_{};
  std::uint32_t total_ops_ = 0;
  std::uint32_t last_cycles_ = 0;
  std::uint32_t status_ = 0;
  svcore::Core core_;

  void reset_execution(bool clear_config);
  void execute_start(std::uint32_t& cycles);
  bool read_word(std::uint64_t address, std::uint32_t& value);
  bool write_word(std::uint64_t address, std::uint32_t value);
};
