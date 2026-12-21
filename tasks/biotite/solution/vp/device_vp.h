#pragma once
#include <algorithm>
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
  using Word = std::uint32_t;
  struct Checkpoint { Word delta = 0, digest0 = 0, digest1 = 0; };
  std::array<Word, 131072> data_{};
  std::array<std::array<Word, 8192>, 2> csr_{};
  std::array<Word, 6> config_{};
  std::array<Word, 2> digest_{};
  std::deque<Checkpoint> checkpoints_;
  Checkpoint shadow_{};
  Word status_ = 0, total_ = 0;

  void clear_execution();
  unsigned execute_start();
  bool access(Word address, Word& value, bool write, sc_core::sc_time& delay);
};
