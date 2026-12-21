#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

class DeviceVP final : public sc_core::sc_module {
 public:
  tlm_utils::simple_target_socket<DeviceVP> sock;
  explicit DeviceVP(sc_core::sc_module_name name);
  void b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay);

 private:
  struct Checkpoint {
    std::uint32_t delta = 0, digest0 = 0, digest1 = 0;
  };
  struct Execution;

  static constexpr std::uint64_t kCsr0Base = 0x80000;
  static constexpr std::uint64_t kCsr1Base = 0x88000;
  static constexpr std::uint64_t kMmioBase = 0x100000;
  static constexpr std::uint64_t kMmioEnd = 0x100040;
  std::array<std::uint32_t, 131072> data_{};
  std::array<std::array<std::uint32_t, 8192>, 2> csr_{};
  std::array<std::uint32_t, 6> stream_regs_{};
  std::array<std::uint32_t, 2> digest_{};
  std::deque<Checkpoint> pending_checkpoints_;
  Checkpoint checkpoint_shadow_{};
  std::uint32_t total_ops_ = 0, last_cycles_ = 0, status_ = 0;

  void reset_execution();
  void execute_start();
  bool read_word(std::uint64_t address, std::uint32_t& value);
  bool write_word(std::uint64_t address, std::uint32_t value);
};
