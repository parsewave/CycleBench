#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include "machine.h"

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);
private:
    texture::Image image;
    texture::Output result;
    unsigned stream = 0, index = 0, address = 0;
};
