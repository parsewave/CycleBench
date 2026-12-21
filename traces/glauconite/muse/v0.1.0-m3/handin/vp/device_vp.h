#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <vector>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> socket{"socket"};
    explicit DeviceVp(sc_core::sc_module_name name);
    void transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);

    struct Record { uint32_t core=0, idx=0, dt=0, digest=0; };
    std::array<std::array<uint32_t,1024>,3> imem{};
    std::array<uint32_t,3> imem_len{};
    std::array<uint8_t,65536> dmem_init{};
    uint32_t target_n=0;
    uint32_t cap=300000;
    uint32_t status_word=0;
    std::array<uint32_t,3> totals{};
    uint32_t mem_crc=0;
    std::vector<Record> records;
    void run_device();
};
