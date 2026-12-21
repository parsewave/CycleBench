#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <cstdint>
#include "vp_sim.h"

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    texvp::DeviceSim sim_;
    uint32_t imem_stream_ = 0;
    uint32_t imem_addr_ = 0;
    uint32_t cfg_addr_ = 0;
};
