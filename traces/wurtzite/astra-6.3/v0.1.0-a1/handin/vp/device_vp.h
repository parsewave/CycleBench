#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <vector>

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target{"target"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    std::array<std::vector<uint32_t>, 2> instruction_words;
    std::array<uint32_t, 131072> memory{};
    bool started = false;
    bool done = false;
    bool timeout = false;
    std::vector<std::array<uint32_t, 4>> records;
    void reset_state();
    void run_device();
};
