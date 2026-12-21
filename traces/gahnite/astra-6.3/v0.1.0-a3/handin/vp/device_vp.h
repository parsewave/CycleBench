#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);
private:
    using Word = std::uint32_t;
    struct Machine;
    Word code[2][1024]{};
    Word config[16384]{};
    Word stream = 0, pc = 0, index = 0;
    Word status = 0, count = 0;
    Word records[3072]{}, ops[2]{}, digest[2]{};
    void reset();
    void defaults();
    void start();
};
