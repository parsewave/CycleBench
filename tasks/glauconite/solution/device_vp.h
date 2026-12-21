#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include "types.h"

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> socket{"socket"};
    explicit DeviceVp(sc_core::sc_module_name name);
    void transport(tlm::tlm_generic_payload &tx, sc_core::sc_time &delay);

  private:
    vp::Image image;
    vp::Results results;
    tlm::tlm_response_status write(vp::Word address, vp::Word value, sc_core::sc_time &delay);
    tlm::tlm_response_status read(vp::Word address, vp::Word &value) const;
};
