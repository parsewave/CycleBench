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
private:
    struct Record { uint32_t core=0, idx=0, dt=0, digest=0; };
    std::array<std::array<uint32_t,1024>,3> imem_{};
    std::array<uint8_t,65536> dmem_{};
    uint32_t target_n_=0;
    uint32_t cap_=300000;
    uint32_t status_=0;
    std::array<uint32_t,3> totals_{};
    uint32_t mem_crc_=0;
    std::vector<Record> records_;
    long long run_and_fill();
};
