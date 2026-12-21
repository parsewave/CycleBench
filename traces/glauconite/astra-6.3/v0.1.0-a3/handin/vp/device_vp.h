#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <vector>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> socket{"socket"};
    explicit DeviceVp(sc_core::sc_module_name name);
    void transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);

private:
    std::array<std::array<uint32_t,1024>,3> text_{};
    std::array<unsigned,3> loaded_{};
    std::array<uint32_t,65536/4> data_{};
    uint32_t target_=0, cap_=300000;
    bool running_=false, done_=false, timed_out_=false;
    std::array<uint32_t,3> total_{};
    struct Entry { uint32_t core=0, index=0, ticks=0, digest=0; };
    std::vector<Entry> entries_;
    uint32_t memory_crc_=0;
    void execute(sc_core::sc_time& delay);
};
