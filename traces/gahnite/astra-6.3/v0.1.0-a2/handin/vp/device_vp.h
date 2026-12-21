#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include "processor.h"

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);
private:
    tex::Device device;
    uint32_t stream = 0, index = 0, config = 0;
};
