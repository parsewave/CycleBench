#pragma once
#include <array>
#include <cstdint>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> socket{"socket"};
    explicit DeviceVp(sc_core::sc_module_name name);
    void transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);

private:
    using Word = std::uint32_t;
    std::array<std::array<Word, 1024>, 3> program{};
    std::array<Word, 16384> data{};
    std::array<Word, 96 * 4> records{};
    std::array<Word, 3> totals{};
    Word target = 0, cap = 300000, status = 0, checksum = 0;
    void execute(sc_core::sc_time& delay);
};
