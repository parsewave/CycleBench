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

    std::array<std::array<std::uint32_t,4096>,2> imem{};
    std::array<std::uint32_t,131072> dmem{};
    struct Record { std::uint32_t id=0; std::uint32_t delta=0; std::uint32_t crc=0; };
    std::vector<Record> records;
    bool done=false;
    bool timeout=false;
    void reset_all();
    void run_sim();
};
